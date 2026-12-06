"""Train the Vocos vocoder (mel -> audio) from scratch on cached train audio chunks (src/data/export_vocoder_audio.py).

Input mels are computed on the GPU from each audio crop with the same settings as the mel cache, then band
normalised with the sealed train statistics, so the vocoder sees exactly what the decoder and renderer output.
Validation: the 3 fixed chunks of every validation track; mel L1 (dB, the model's own feature) and a
multi-resolution log-STFT distance against the 22 kHz audio. Best checkpoint by val mel L1.
"""
import argparse
import math
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split, track_weights  # noqa: E402
from src.eval.export_metrics import export_curves  # noqa: E402
from src.experiments import snapshot_code  # noqa: E402
from src.models.vocos import (Discriminators, MelFeatures, Vocos, feature_matching, hinge_d,  # noqa: E402
                              hinge_g)
from src.train.train_vqvae import Log, git_hash, load_config  # noqa: E402

STFT_RESOLUTIONS = ((512, 128), (1024, 256), (2048, 512))


class AudioCrops(Dataset):
    """Random crops from a track's cached chunks (training)."""

    def __init__(self, rows, audio_dir, samples):
        self.paths = [os.path.join(audio_dir, f"{r['track_id']}.npy") for r in rows]
        self.samples = samples

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        chunks = np.load(self.paths[index], mmap_mode="r")
        c = int(torch.randint(0, chunks.shape[0], ()).item())
        start = int(torch.randint(0, chunks.shape[1] - self.samples + 1, ()).item())
        return torch.from_numpy(chunks[c, start:start + self.samples].astype(np.float32) / 32767)


def val_audio(rows, audio_dir):
    return torch.from_numpy(np.concatenate([np.load(os.path.join(audio_dir, f"{r['track_id']}.npy"))
                                            for r in rows]).astype(np.float32) / 32767)


def lr_at(step, tcfg):
    warm = min(1.0, step / max(1, tcfg["warmup_steps"]))
    progress = min(1.0, step / tcfg["max_steps"])
    return tcfg["lr"] * warm * (tcfg["min_lr_ratio"] + (1 - tcfg["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * progress)))


def stft_distance(a, b):
    total = 0.0
    for n_fft, hop in STFT_RESOLUTIONS:
        w = torch.hann_window(n_fft, device=a.device)
        sa = torch.stft(a, n_fft, hop, n_fft, w, return_complex=True).abs().clamp(min=1e-5).log()
        sb = torch.stft(b, n_fft, hop, n_fft, w, return_complex=True).abs().clamp(min=1e-5).log()
        total += float((sa - sb).abs().mean())
    return total / len(STFT_RESOLUTIONS)


@torch.no_grad()
def validate(gen, wavs, features, normalise, batch, device):
    gen.eval()
    mel_l1, stft, outs = 0.0, 0.0, []
    for i in range(0, len(wavs), batch):
        real = wavs[i:i + batch].to(device)
        mel = features(real)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake = gen(normalise(mel))
        n = min(real.shape[1], fake.shape[1])
        real, fake = real[:, :n], fake[:, :n]
        mel_l1 += float((features(fake) - features(real)).abs().mean()) * len(real)
        stft += stft_distance(real, fake) * len(real)
        if i == 0:
            outs = (real[:2].cpu(), fake[:2].float().cpu())
    gen.train()
    return {"mel_l1_db": mel_l1 / len(wavs), "stft": stft / len(wavs)}, outs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/vocos.yaml")
    p.add_argument("--run-name")
    p.add_argument("--set", nargs="*", default=[], help="overrides such as train.max_steps=2000")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    with open(cfg["data_config"], encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    run_name = args.run_name or cfg["run_name"]
    run_dir = os.path.join(cfg["out_dir"], run_name)
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "samples"), exist_ok=True)
    log = Log(os.path.join(run_dir, "train.log"))
    tcfg, dcfg = cfg["train"], cfg["data"]

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    train_rows = load_split(dcfg["manifest"], "train")
    val_rows = load_split(dcfg["manifest"], "validation")
    train_set = AudioCrops(train_rows, dcfg["audio_dir"], dcfg["segment_samples"])
    weights = track_weights(train_rows, dcfg["style_balance_power"], dcfg["artist_balance_power"])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows) * 100, replacement=True)
    loader = DataLoader(train_set, dcfg["batch_size"], sampler=sampler, num_workers=dcfg["workers"], pin_memory=True,
                        drop_last=True, persistent_workers=dcfg["workers"] > 0)
    val_wavs = val_audio(val_rows, dcfg["audio_dir"])

    stats = np.load(dcfg["stats_path"])
    band_mean = torch.from_numpy(stats["band_mean"].astype(np.float32))[:, None].to(device)
    band_std = torch.from_numpy(stats["band_std"].astype(np.float32))[:, None].to(device)
    normalise = lambda mel: (mel - band_mean) / band_std  # noqa: E731
    features = MelFeatures(audio).to(device)

    gen = Vocos(cfg["model"], audio).to(device)
    disc = Discriminators().to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=tcfg["lr"], betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=tcfg["lr"], betas=(0.8, 0.9))
    step, best, stale = 0, math.inf, 0
    last_path = os.path.join(run_dir, "checkpoints", "last.pt")
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        gen.load_state_dict(state["gen"])
        disc.load_state_dict(state["disc"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        step, best, stale = state["step"], state["best"], state["stale"]
        log(f"resumed from step {step}, best {best:.4f}")
    else:
        snapshot_code(run_dir)
        with open(os.path.join(run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump({**cfg, "audio": audio, "git_hash": git_hash(), "torch": str(torch.__version__)}, f,
                           sort_keys=False)

    log(f"run={run_name} gen={sum(x.numel() for x in gen.parameters()) / 1e6:.1f}M "
        f"disc={sum(x.numel() for x in disc.parameters()) / 1e6:.1f}M train={len(train_rows)} "
        f"val_clips={len(val_wavs)} device={torch.cuda.get_device_name(0)}")
    writer = SummaryWriter(os.path.join(run_dir, "tensorboard"))

    def checkpoint(path):
        torch.save({"gen": gen.state_dict(), "disc": disc.state_dict(), "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(), "step": step, "best": best, "stale": stale, "config": cfg,
                    "audio": audio, "band_mean": band_mean.cpu(), "band_std": band_std.cpu()}, path)

    def log_mag(wav):
        return 0.5 * features.power(wav).clamp(min=1e-10).log()

    meter = {k: 0.0 for k in ("d", "g", "fm", "mel")}
    count, tick, tick_step = 0, time.time(), step
    while step < tcfg["max_steps"] and stale < tcfg["patience"]:
        for real in loader:
            real = real.to(device, non_blocking=True)
            lr = lr_at(step, tcfg)
            for opt in (opt_g, opt_d):
                for group in opt.param_groups:
                    group["lr"] = lr
            mel = features(real)
            gan = step >= tcfg["gan_start_step"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fake = gen(normalise(mel))[:, :real.shape[1]]

            d_loss = torch.zeros((), device=device)
            if gan:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    real_mpd, real_mrd = disc(real)
                    fake_mpd, fake_mrd = disc(fake.detach())
                    d_loss = hinge_d(real_mpd, fake_mpd) + tcfg["mrd_weight"] * hinge_d(real_mrd, fake_mrd)
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), tcfg["grad_clip"])
                opt_d.step()

            mel_loss = F.l1_loss(log_mag(fake), log_mag(real))
            g_loss = fm_loss = torch.zeros((), device=device)
            if gan:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    real_mpd, real_mrd = disc(real)
                    fake_mpd, fake_mrd = disc(fake)
                    g_loss = hinge_g(fake_mpd) + tcfg["mrd_weight"] * hinge_g(fake_mrd)
                    fm_loss = feature_matching(real_mpd, fake_mpd) + tcfg["mrd_weight"] * feature_matching(real_mrd, fake_mrd)
            total = g_loss + fm_loss + tcfg["mel_weight"] * mel_loss
            if not torch.isfinite(total):
                log(f"ERROR non-finite loss at step {step}, stopping")
                raise SystemExit(1)
            opt_g.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), tcfg["grad_clip"])
            opt_g.step()
            step += 1
            for k, v in (("d", d_loss), ("g", g_loss), ("fm", fm_loss), ("mel", mel_loss)):
                meter[k] += float(v.detach())
            count += 1

            if step % tcfg["log_every"] == 0:
                speed = (step - tick_step) / max(1e-6, time.time() - tick)
                eta_h = (tcfg["max_steps"] - step) / max(1e-6, speed) / 3600
                m = {k: v / count for k, v in meter.items()}
                log(f"[vocos] step {step}/{tcfg['max_steps']} | mel {m['mel']:.4f} | g {m['g']:.3f} | fm {m['fm']:.3f} | "
                    f"d {m['d']:.3f} | {speed:.2f} it/s | GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB | "
                    f"ETA {eta_h:.1f}h")
                for k, v in m.items():
                    writer.add_scalar(f"train/{k}", v, step)
                writer.add_scalar("train/lr", lr, step)
                meter = {k: 0.0 for k in meter}
                count, tick, tick_step = 0, time.time(), step

            if step % tcfg["val_every"] == 0 or step == tcfg["max_steps"]:
                result, (vr, vf) = validate(gen, val_wavs, features, normalise, dcfg["batch_size"], device)
                for k, v in result.items():
                    writer.add_scalar(f"val/{k}", v, step)
                improved = result["mel_l1_db"] < best
                if improved:
                    best, stale = result["mel_l1_db"], 0
                    checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"))
                else:
                    stale += 1
                checkpoint(last_path)
                log(f"[vocos] VAL step {step} | mel_l1 {result['mel_l1_db']:.3f} dB | stft {result['stft']:.4f} | "
                    f"best {best:.3f} | {'NEW BEST saved' if improved else f'no improvement {stale}/' + str(tcfg['patience'])}")
                export_curves(run_dir)
                for i in range(len(vf)):
                    sf.write(os.path.join(run_dir, "samples", f"step{step:07d}_{i}_vocos.wav"), vf[i].numpy(),
                             audio["sample_rate"])
                    if step == tcfg["val_every"]:
                        sf.write(os.path.join(run_dir, "samples", f"real_{i}.wav"), vr[i].numpy(), audio["sample_rate"])
                writer.flush()
                tick, tick_step = time.time(), step

            if step >= tcfg["max_steps"] or stale >= tcfg["patience"]:
                break

    checkpoint(last_path)
    log(f"finished at step {step}, best val mel L1 {best:.3f} dB" + (" (early stopping)" if stale >= tcfg["patience"] else ""))
    writer.close()


if __name__ == "__main__":
    main()
