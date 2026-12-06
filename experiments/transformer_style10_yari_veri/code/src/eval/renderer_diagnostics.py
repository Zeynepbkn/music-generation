"""Oracle comparison: render the same real tokens with the VQ-VAE decoder and the flow renderer, then measure both."""
import argparse
import csv
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import TokenMelSegments, load_split  # noqa: E402
from src.eval.vqvae_diagnostics import REGIONS, chroma  # noqa: E402
from src.models.renderer import MelFlowUNet, codebooks_from, heun_sample  # noqa: E402
from src.experiments import experiment_dir, resolve_checkpoint  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402


def measure(real, fake, audio):
    row = {"l1_db": float(np.abs(real - fake).mean())}
    row.update({f"l1_{k}": float(np.abs(real[a:b] - fake[a:b]).mean()) for k, (a, b) in REGIONS.items()})
    row["frame_change_ratio"] = float(np.abs(np.diff(fake, axis=1)).mean() / np.abs(np.diff(real, axis=1)).mean())
    row["chroma_corr"] = float(np.corrcoef(chroma(real, audio).ravel(), chroma(fake, audio).ravel())[0, 1])
    return row


def write_wav(path, mel_db, audio):
    wav = librosa.feature.inverse.mel_to_audio(
        librosa.db_to_power(mel_db), sr=audio["sample_rate"], n_fft=audio["n_fft"], hop_length=audio["hop_length"],
        win_length=audio["win_length"], fmin=audio["fmin"], fmax=audio["fmax"], power=2.0, n_iter=64)
    sf.write(path, np.clip(wav, -1, 1), audio["sample_rate"], subtype="PCM_16")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tracks", type=int, default=299)
    p.add_argument("--wavs", type=int, default=6)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--out-dir", help="default: experiments/<name>/diagnostics")
    p.add_argument("--wav-dir", help="default: the same folder as --out-dir")
    args = p.parse_args()

    torch.set_num_threads(2)
    args.out_dir = args.out_dir or os.path.join(experiment_dir(args.checkpoint), "diagnostics")
    args.wav_dir = args.wav_dir or args.out_dir
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    vq_state = torch.load(resolve_checkpoint(cfg["vqvae_checkpoint"]), map_location="cpu", weights_only=False)
    vqvae = VQVAE(vq_state["config"]["model"]).to(device).eval()
    vqvae.load_state_dict(vq_state["model"])
    renderer = MelFlowUNet(cfg["model"], codebooks_from(vq_state["model"])).to(device).eval()
    renderer.load_state_dict(state["ema"])

    rows = load_split(cfg["data"]["manifest"], "validation")
    rows = rows[:: max(1, len(rows) // args.tracks)][:args.tracks]
    data = TokenMelSegments(rows, cfg["data"], random_crop=False)
    stats = np.load(cfg["data"]["stats_path"])
    mean, std = float(stats["mean"]), float(stats["std"])
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.wav_dir, exist_ok=True)

    tracks = []
    for i in range(len(data)):
        mel, tokens = data[i]
        tokens = tokens[None].to(device)
        noise = torch.randn(mel[None].shape, device=device, generator=torch.Generator(device=device).manual_seed(i))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            sampled = heun_sample(renderer, tokens, args.steps, noise)
            levels = torch.arange(tokens.shape[1], device=device)[None, :, None]
            quantised = renderer.tokens.codebooks[levels, tokens].sum(dim=1).permute(0, 2, 1)
            decoded = vqvae.decoder(quantised)
        real = mel.numpy() * data.band_std + data.band_mean
        flow = sampled[0].float().cpu().numpy() * data.band_std + data.band_mean
        decoder = decoded[0].float().cpu().numpy() * std + mean
        row = {"track_id": rows[i]["track_id"], "style": rows[i]["style"]}
        for name, fake in (("decoder", decoder), ("renderer", flow)):
            row.update({f"{name}_{k}": v for k, v in measure(real, fake, audio).items()})
        tracks.append(row)
        if i < args.wavs:
            for tag, mel_db in (("gercek_mel", real), ("vqvae_decoder", decoder), ("renderer", flow)):
                write_wav(os.path.join(args.wav_dir, f"{i + 1:02d}_{rows[i]['style']}_{tag}.wav"), mel_db, audio)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(data)}", flush=True)

    with open(os.path.join(args.out_dir, "tracks.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(tracks[0]))
        writer.writeheader()
        writer.writerows(tracks)
    summary = {"step": state["step"], "best_val_loss": state["best"], "tracks": len(tracks), "sample_steps": args.steps}
    for key in tracks[0]:
        if key not in ("track_id", "style"):
            values = [t[key] for t in tracks]
            summary[key], summary[f"{key}_std"] = float(np.mean(values)), float(np.std(values, ddof=1))
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    for key in ("l1_db", "frame_change_ratio", "chroma_corr"):
        print(f"{key}: decoder={summary['decoder_' + key]:.3f} renderer={summary['renderer_' + key]:.3f}")


if __name__ == "__main__":
    main()
