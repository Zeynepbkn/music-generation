"""Measure what a VQ-VAE checkpoint loses per frequency region and how well it keeps pitch content."""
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
from src.data.mel_dataset import MelSegments, load_split  # noqa: E402
from src.experiments import experiment_dir  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402

REGIONS = {"bass_0-40": (0, 40), "mid_40-90": (40, 90), "high_90-128": (90, 128)}


def chroma(mel_db, audio):
    power = librosa.feature.inverse.mel_to_stft(librosa.db_to_power(mel_db), sr=audio["sample_rate"], n_fft=audio["n_fft"],
                                                fmin=audio["fmin"], fmax=audio["fmax"], power=2.0)
    return librosa.feature.chroma_stft(S=power, sr=audio["sample_rate"], n_fft=audio["n_fft"], hop_length=audio["hop_length"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tracks", type=int, default=24)
    p.add_argument("--wavs", type=int, default=4)
    p.add_argument("--out-dir", help="default: experiments/<name>/diagnostics")
    args = p.parse_args()

    torch.set_num_threads(2)
    args.out_dir = args.out_dir or os.path.join(experiment_dir(args.checkpoint), "diagnostics")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    model = VQVAE(cfg["model"])
    model.load_state_dict(state["model"])
    model.eval()

    rows = load_split(cfg["data"]["manifest"], "validation")
    rows = rows[:: max(1, len(rows) // args.tracks)][:args.tracks]
    data = MelSegments(rows, cfg["data"], random_crop=False)
    mean, std = data.mean, data.std
    tokens_per_s = audio["sample_rate"] / audio["hop_length"] / 2 ** len(cfg["model"]["channels"])
    bits = np.log2(model.quantizer.size) * (cfg["model"].get("rvq_levels", 1) if cfg["model"]["quantizer"] == "rvq" else 1)
    print(f"step={state['step']} tokens/s={tokens_per_s:.1f} bits/token={bits:.1f} bitrate={tokens_per_s * bits:.0f} bit/s")

    os.makedirs(args.out_dir, exist_ok=True)
    region = {k: [] for k in REGIONS}
    temporal, corr, tracks = [], [], []
    for i in range(len(data)):
        mel = data[i].unsqueeze(0)
        with torch.no_grad():
            out = model(mel)[0]
        real, fake = mel[0].numpy() * std + mean, out[0].numpy() * std + mean
        for name, (a, b) in REGIONS.items():
            band_real, band_fake = real[a:b], fake[a:b]
            region[name].append((np.abs(band_real - band_fake).mean(), band_real.mean(), band_fake.mean()))
        temporal.append((np.diff(real, axis=1).__abs__().mean(), np.diff(fake, axis=1).__abs__().mean()))
        c_real, c_fake = chroma(real, audio), chroma(fake, audio)
        corr.append(float(np.corrcoef(c_real.ravel(), c_fake.ravel())[0, 1]))
        tracks.append({"track_id": rows[i]["track_id"], "style": rows[i]["style"], "l1_db": float(np.abs(real - fake).mean()),
                       **{f"l1_{k}": float(v[-1][0]) for k, v in region.items()},
                       "frame_change_ratio": float(temporal[-1][1] / temporal[-1][0]), "chroma_corr": corr[-1]})
        if i < args.wavs:
            for tag, data_db in (("gercek_mel", real), ("vqvae", fake)):
                wav = librosa.feature.inverse.mel_to_audio(
                    librosa.db_to_power(data_db), sr=audio["sample_rate"], n_fft=audio["n_fft"], hop_length=audio["hop_length"],
                    win_length=audio["win_length"], fmin=audio["fmin"], fmax=audio["fmax"], power=2.0, n_iter=64)
                sf.write(os.path.join(args.out_dir, f"{i + 1:02d}_{rows[i]['style']}_{tag}.wav"), np.clip(wav, -1, 1),
                         audio["sample_rate"], subtype="PCM_16")

    for name, values in region.items():
        l1, r, f = np.mean(values, axis=0)
        print(f"{name}: L1={l1:.2f} dB real_mean={r:.1f} recon_mean={f:.1f}")
    change = np.mean(temporal, axis=0)
    print(f"frame-to-frame change: real={change[0]:.2f} dB recon={change[1]:.2f} dB (ratio {change[1] / change[0]:.2f})")
    print(f"chroma correlation: mean={np.mean(corr):.3f} min={np.min(corr):.3f} max={np.max(corr):.3f}")

    with open(os.path.join(args.out_dir, "tracks.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(tracks[0]))
        writer.writeheader()
        writer.writerows(tracks)
    summary = {"step": state["step"], "best_val_loss": state["best"], "bitrate_bps": float(tokens_per_s * bits), "tracks": len(tracks),
               "frame_change_ratio": float(change[1] / change[0])}
    for key in ("l1_db", *(f"l1_{k}" for k in REGIONS), "chroma_corr"):
        values = [t[key] for t in tracks]
        summary[key], summary[f"{key}_std"] = float(np.mean(values)), float(np.std(values, ddof=1))
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
