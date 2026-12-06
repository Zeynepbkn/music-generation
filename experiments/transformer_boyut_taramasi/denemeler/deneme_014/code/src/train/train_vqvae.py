"""Train the mel VQ-VAE with validation, checkpoints, TensorBoard logs and early stopping."""
import argparse
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import MelSegments, load_split, track_weights  # noqa: E402
from src.eval.export_metrics import export_curves  # noqa: E402
from src.experiments import snapshot_code  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402


def load_config(path, overrides):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(value)
    return cfg


class Log:
    """Print to the terminal and mirror every line to train.log."""

    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8", buffering=1)

    def __call__(self, text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        self.file.write(line + "\n")


def git_hash():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return "no commit"


def code_stats(counts):
    probs = counts.float() / counts.sum().clamp(min=1)
    nonzero = probs[probs > 0]
    return float(torch.exp(-(nonzero * nonzero.log()).sum())), float((counts > 0).float().mean())


def learning_rate(step, cfg):
    warm = min(1.0, step / max(1, cfg["warmup_steps"]))
    span = max(1, cfg["max_steps"] - cfg["warmup_steps"])
    progress = min(1.0, max(0, step - cfg["warmup_steps"]) / span)
    return cfg["lr"] * warm * 0.5 * (1 + math.cos(math.pi * progress))


def reconstruction_loss(output, target, cfg):
    """L1 and MSE on mel values plus L1 on frame-to-frame change, which penalises smeared onsets."""
    loss = F.l1_loss(output, target) + cfg["mse_weight"] * F.mse_loss(output, target)
    return loss + cfg["delta_weight"] * F.l1_loss(output.diff(dim=-1), target.diff(dim=-1))


def chroma_matrix(audio):
    """(12, n_mels) map from mel power to chroma: each STFT bin as the weighted mean of the mel bands that cover it."""
    import librosa
    mel = librosa.filters.mel(sr=audio["sample_rate"], n_fft=audio["n_fft"], n_mels=audio["n_mels"], fmin=audio["fmin"],
                              fmax=audio["fmax"])
    back = mel.T / np.clip(mel.T.sum(axis=1, keepdims=True), 1e-8, None)
    return torch.from_numpy((librosa.filters.chroma(sr=audio["sample_rate"], n_fft=audio["n_fft"]) @ back).astype(np.float32))


def chroma_target(mel, matrix, mean, std, stride):
    """Unit-length chroma per token frame (B, 12, tokens) from normalised log-mel."""
    power = torch.pow(10.0, (mel.float() * std + mean) / 10)
    return F.normalize(F.avg_pool1d(torch.einsum("cm,bmt->bct", matrix, power), stride), dim=1)


def sample_keep(batch, levels, prob, device):
    """Level dropout: with probability prob an item keeps only its first k levels, k uniform in 1..levels."""
    keep = torch.randint(1, levels + 1, (batch,), device=device)
    keep[torch.rand(batch, device=device) >= prob] = levels
    return keep


@torch.no_grad()
def validate_levels(model, loader, device, std):
    """L1 (dB) when the decoder gets only the first k levels, k = 1..levels."""
    model.eval()
    levels = len(model.quantizer.levels)
    totals, batches = [0.0] * levels, 0
    for mel in loader:
        mel = mel.to(device, non_blocking=True)
        for k in range(1, levels + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(mel, torch.full((mel.shape[0],), k, device=device))[0]
            totals[k - 1] += float(F.l1_loss(out.float(), mel))
        batches += 1
    model.train()
    return [t / batches * std for t in totals]


@torch.no_grad()
def validate(model, loader, cfg, device, std):
    model.eval()
    size = model.quantizer.size
    counts = torch.zeros(size, device=device, dtype=torch.long)
    total, l1_total, batches = 0.0, 0.0, 0
    sample = None
    for mel in loader:
        mel = mel.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, indices, _ = model(mel)
        out = out.float()
        total += float(reconstruction_loss(out, mel, cfg["train"]))
        l1_total += float(F.l1_loss(out, mel))
        counts += torch.bincount(indices.flatten(), minlength=size)
        batches += 1
        if sample is None:
            sample = (mel[:cfg["train"]["sample_count"]].cpu(), out[:cfg["train"]["sample_count"]].cpu())
    model.train()
    perplexity, usage = code_stats(counts)
    return {"loss": total / batches, "l1_db": l1_total / batches * std, "perplexity": perplexity, "usage": usage}, sample


def save_samples(sample, step, run_dir, writer, mean, std, cfg):
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf

    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    target, output = sample
    folder = os.path.join(run_dir, "samples", f"step_{step:07d}")
    os.makedirs(folder, exist_ok=True)
    for i in range(len(target)):
        real, fake = (x[i].numpy() * std + mean for x in (target, output))
        fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        for ax, data, title in zip(axes, (real, fake), ("gercek", "rekonstruksiyon")):
            ax.imshow(data, origin="lower", aspect="auto", vmin=mean - 2 * std, vmax=mean + 2 * std)
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, f"mel_{i}.png"), dpi=90)
        writer.add_figure(f"mel/{i}", fig, step)
        plt.close(fig)
        audio_out = librosa.feature.inverse.mel_to_audio(
            librosa.db_to_power(fake), sr=audio["sample_rate"], n_fft=audio["n_fft"], hop_length=audio["hop_length"],
            win_length=audio["win_length"], fmin=audio["fmin"], fmax=audio["fmax"], power=2.0, n_iter=cfg["griffin_lim_iters"])
        sf.write(os.path.join(folder, f"audio_{i}.wav"), np.clip(audio_out, -1, 1), audio["sample_rate"], subtype="PCM_16")
        writer.add_audio(f"audio/{i}", np.clip(audio_out, -1, 1), step, sample_rate=audio["sample_rate"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/vqvae.yaml")
    p.add_argument("--run-name")
    p.add_argument("--set", nargs="*", default=[], help="overrides such as train.max_steps=8000")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    run_name = args.run_name or cfg["run_name"]
    run_dir = os.path.join(cfg["out_dir"], run_name)
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    log = Log(os.path.join(run_dir, "train.log"))
    tcfg = cfg["train"]

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    train_rows = load_split(cfg["data"]["manifest"], "train")
    val_rows = load_split(cfg["data"]["manifest"], "validation")
    train_set = MelSegments(train_rows, cfg["data"], random_crop=True)
    val_set = MelSegments(val_rows, cfg["data"], random_crop=False)
    weights = track_weights(train_rows, cfg["data"]["style_balance_power"], cfg["data"]["artist_balance_power"])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows) * 50, replacement=True)
    workers = cfg["data"]["workers"]
    train_loader = DataLoader(train_set, cfg["data"]["batch_size"], sampler=sampler, num_workers=workers, pin_memory=True,
                              drop_last=True, persistent_workers=workers > 0)
    val_loader = DataLoader(val_set, cfg["data"]["batch_size"], num_workers=min(2, workers), pin_memory=True)

    model = VQVAE(cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], betas=(0.9, 0.99), weight_decay=0.01)
    step, best, stale = 0, math.inf, 0
    last_path = os.path.join(run_dir, "checkpoints", "last.pt")
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best, stale = state["step"], state["best"], state["stale"]
        log(f"resumed from step {step}, best {best:.4f}")
    else:
        snapshot_code(run_dir)
        with open(os.path.join(run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump({**cfg, "git_hash": git_hash(), "torch": str(torch.__version__)}, f, sort_keys=False)

    params = sum(x.numel() for x in model.parameters())
    log(f"run={run_name} quantizer={cfg['model']['quantizer']} codes={model.quantizer.size} params={params / 1e6:.1f}M "
        f"train={len(train_rows)} val={len(val_rows)} device={torch.cuda.get_device_name(0)}")
    writer = SummaryWriter(os.path.join(run_dir, "tensorboard"))
    stats = np.load(cfg["data"]["stats_path"])
    mean, std = float(stats["mean"]), float(stats["std"])

    def checkpoint(path):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "best": best,
                    "stale": stale, "config": cfg}, path)

    dropout, chroma_weight = cfg["model"].get("level_dropout", 0), tcfg.get("chroma_weight", 0)
    rvq = cfg["model"]["quantizer"] == "rvq"
    if chroma_weight:
        with open("configs/data.yaml", encoding="utf-8") as f:
            matrix = chroma_matrix(yaml.safe_load(f)["audio"]).to(device)
        stride = 2 ** len(cfg["model"]["channels"])
    log(f"level_dropout={dropout} chroma_weight={chroma_weight}")
    for path in cfg.get("preregistration", []):
        import hashlib
        with open(path, "rb") as f:
            log(f"preregistration {path} sha256={hashlib.sha256(f.read()).hexdigest()}")

    model.train()
    counts = torch.zeros(model.quantizer.size, device=device, dtype=torch.long)
    meter = {"loss": 0.0, "commit": 0.0, "chroma": 0.0, "n": 0}
    tick, tick_step = time.time(), step
    while step < tcfg["max_steps"] and stale < tcfg["patience"]:
        for mel in train_loader:
            mel = mel.to(device, non_blocking=True)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, tcfg)
            keep = sample_keep(mel.shape[0], cfg["model"]["rvq_levels"], dropout, device) if dropout else None
            chroma = torch.zeros((), device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, indices, commit = model(mel, keep)
                recon = reconstruction_loss(out.float(), mel, tcfg)
                if chroma_weight:
                    predicted = F.normalize(model.chroma().float(), dim=1)
                    chroma = (1 - (predicted * chroma_target(mel, matrix, mean, std, stride)).sum(dim=1)).mean()
            loss = recon + commit + chroma_weight * chroma
            if not torch.isfinite(loss):
                log(f"ERROR non-finite loss at step {step}, stopping")
                raise SystemExit(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            optimizer.step()
            step += 1
            counts += torch.bincount(indices.detach().flatten(), minlength=model.quantizer.size)
            meter["loss"] += float(recon.detach())
            meter["commit"] += float(commit.detach())
            meter["chroma"] += float(chroma.detach())
            meter["n"] += 1

            if step % tcfg["log_every"] == 0:
                speed = (step - tick_step) / max(1e-6, time.time() - tick)
                perplexity, usage = code_stats(counts)
                eta_h = (tcfg["max_steps"] - step) / max(1e-6, speed) / 3600
                memory = torch.cuda.max_memory_allocated() / 1e9
                log(f"[vqvae] step {step}/{tcfg['max_steps']} | loss {meter['loss'] / meter['n']:.4f} | commit "
                    f"{meter['commit'] / meter['n']:.4f} | perplexity {perplexity:.0f} | code_use {usage:.0%} | "
                    f"{speed:.1f} it/s | GPU {memory:.1f} GB | ETA {eta_h:.1f}h"
                    + (f" | chroma {meter['chroma'] / meter['n']:.4f}" if chroma_weight else ""))
                writer.add_scalar("train/loss", meter["loss"] / meter["n"], step)
                writer.add_scalar("train/perplexity", perplexity, step)
                writer.add_scalar("train/code_usage", usage, step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                counts.zero_()
                meter = {"loss": 0.0, "commit": 0.0, "chroma": 0.0, "n": 0}
                tick, tick_step = time.time(), step

            if step % tcfg["val_every"] == 0 or step == tcfg["max_steps"]:
                result, sample = validate(model, val_loader, cfg, device, std)
                for key, value in result.items():
                    writer.add_scalar(f"val/{key}", value, step)
                healthy = result["usage"] >= tcfg["min_code_usage"]
                improved = healthy and result["loss"] < best
                if improved:
                    best, stale = result["loss"], 0
                    checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"))
                else:
                    stale += 1
                checkpoint(last_path)
                log(f"[vqvae] VAL step {step} | loss {result['loss']:.4f} | L1 {result['l1_db']:.2f} dB | perplexity "
                    f"{result['perplexity']:.0f} | code_use {result['usage']:.0%} | best {best:.4f} | "
                    f"{'NEW BEST saved' if improved else f'no improvement {stale}/' + str(tcfg['patience'])}"
                    f"{'' if healthy else ' | LOW CODE USAGE'}")
                if rvq:
                    by_level = validate_levels(model, val_loader, device, std)
                    log(f"[vqvae] LEVELS step {step} | L1 with the first 1/2/.. levels "
                        f"{'/'.join(f'{v:.2f}' for v in by_level)} dB")
                export_curves(run_dir)
                save_samples(sample, step, run_dir, writer, mean, std, tcfg)
                writer.flush()
                tick, tick_step = time.time(), step

            if step >= tcfg["max_steps"] or stale >= tcfg["patience"]:
                break

    checkpoint(last_path)
    log(f"finished at step {step}, best val loss {best:.4f}" + (" (early stopping)" if stale >= tcfg["patience"] else ""))
    writer.close()


if __name__ == "__main__":
    main()
