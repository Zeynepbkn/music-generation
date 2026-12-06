"""Train the flow-matching mel renderer on real VQ-VAE tokens, with validation, checkpoints and early stopping."""
import argparse
import copy
import math
import os
import random
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import TokenMelSegments, load_split, track_weights  # noqa: E402
from src.models.renderer import MelFlowUNet, codebooks_from, flow_loss, heun_sample  # noqa: E402
from src.eval.export_metrics import export_curves  # noqa: E402
from src.experiments import resolve_checkpoint, snapshot_code  # noqa: E402
from src.train.train_vqvae import Log, git_hash, learning_rate, load_config, save_samples  # noqa: E402


@torch.no_grad()
def update_ema(ema, model, decay):
    for target, source in zip(ema.parameters(), model.parameters()):
        target.lerp_(source, 1 - decay)


def random_time(count, device, generator=None):
    """Logit-normal flow time, which concentrates training on the middle of the path."""
    return torch.sigmoid(torch.randn(count, device=device, generator=generator))


@torch.no_grad()
def validate(model, loader, tcfg, device, band_std):
    """Flow loss with fixed noise, plus sampled mels measured in dB on the first validation segments."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(0)
    total, batches, real, fake = 0.0, 0, [], []
    for mel, tokens in loader:
        mel, tokens = mel.to(device, non_blocking=True), tokens.to(device, non_blocking=True)
        noise = torch.randn(mel.shape, device=device, generator=generator)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total += float(flow_loss(model, mel, model.condition(tokens), noise, random_time(len(mel), device, generator)))
            if sum(len(x) for x in real) < tcfg["sample_segments"]:
                fake.append(heun_sample(model, tokens, tcfg["sample_steps"], noise).float().cpu())
                real.append(mel.cpu())
        batches += 1
    real, fake = torch.cat(real)[:tcfg["sample_segments"]], torch.cat(fake)[:tcfg["sample_segments"]]
    scale = torch.from_numpy(band_std)
    real_db, fake_db = real * scale, fake * scale
    change = fake_db.diff(dim=-1).abs().mean() / real_db.diff(dim=-1).abs().mean()
    return {"loss": total / batches, "l1_db": float((real_db - fake_db).abs().mean()), "frame_ratio": float(change)}, (real, fake)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/renderer.yaml")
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
    train_set = TokenMelSegments(train_rows, cfg["data"], random_crop=True)
    val_set = TokenMelSegments(val_rows, cfg["data"], random_crop=False)
    weights = track_weights(train_rows, cfg["data"]["style_balance_power"], cfg["data"]["artist_balance_power"])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows) * 50, replacement=True)
    workers = cfg["data"]["workers"]
    train_loader = DataLoader(train_set, cfg["data"]["batch_size"], sampler=sampler, num_workers=workers, pin_memory=True,
                              drop_last=True, persistent_workers=workers > 0)
    val_loader = DataLoader(val_set, cfg["data"]["batch_size"], num_workers=min(2, workers), pin_memory=True)

    vqvae_state = torch.load(resolve_checkpoint(cfg["vqvae_checkpoint"]), map_location="cpu", weights_only=False)["model"]
    model = MelFlowUNet(cfg["model"], codebooks_from(vqvae_state)).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], betas=(0.9, 0.99), weight_decay=0.01)
    step, best, stale = 0, math.inf, 0
    last_path = os.path.join(run_dir, "checkpoints", "last.pt")
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step, best, stale = state["step"], state["best"], state["stale"]
        log(f"resumed from step {step}, best {best:.4f}")
    else:
        snapshot_code(run_dir)
        with open(os.path.join(run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump({**cfg, "git_hash": git_hash(), "torch": str(torch.__version__)}, f, sort_keys=False)

    log(f"levels given to the renderer: {cfg['data'].get('levels') or 'all'}")
    for path in cfg.get("preregistration", []):
        import hashlib
        with open(path, "rb") as f:
            log(f"preregistration {path} sha256={hashlib.sha256(f.read()).hexdigest()}")
    params = sum(x.numel() for x in model.parameters())
    log(f"run={run_name} params={params / 1e6:.1f}M train={len(train_rows)} val={len(val_rows)} "
        f"device={torch.cuda.get_device_name(0)}")
    writer = SummaryWriter(os.path.join(run_dir, "tensorboard"))
    stats = np.load(cfg["data"]["stats_path"])
    mean, std = float(stats["mean"]), float(stats["std"])
    band_mean, band_std = train_set.band_mean, train_set.band_std

    def checkpoint(path):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                    "best": best, "stale": stale, "config": cfg}, path)

    def to_global(mel):
        """Convert band-normalised mels to the global normalisation expected by save_samples."""
        return (mel * torch.from_numpy(band_std) + torch.from_numpy(band_mean) - mean) / std

    model.train()
    meter = {"loss": 0.0, "n": 0}
    tick, tick_step = time.time(), step
    while step < tcfg["max_steps"] and stale < tcfg["patience"]:
        for mel, tokens in train_loader:
            mel, tokens = mel.to(device, non_blocking=True), tokens.to(device, non_blocking=True)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, tcfg)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = flow_loss(model, mel, model.condition(tokens), torch.randn_like(mel), random_time(len(mel), device))
            if not torch.isfinite(loss):
                log(f"ERROR non-finite loss at step {step}, stopping")
                raise SystemExit(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            optimizer.step()
            update_ema(ema, model, tcfg["ema_decay"])
            step += 1
            meter["loss"] += float(loss.detach())
            meter["n"] += 1

            if step % tcfg["log_every"] == 0:
                speed = (step - tick_step) / max(1e-6, time.time() - tick)
                eta_h = (tcfg["max_steps"] - step) / max(1e-6, speed) / 3600
                memory = torch.cuda.max_memory_allocated() / 1e9
                log(f"[renderer] step {step}/{tcfg['max_steps']} | loss {meter['loss'] / meter['n']:.4f} | "
                    f"{speed:.1f} it/s | GPU {memory:.1f} GB | ETA {eta_h:.1f}h")
                writer.add_scalar("train/loss", meter["loss"] / meter["n"], step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                meter = {"loss": 0.0, "n": 0}
                tick, tick_step = time.time(), step

            if step % tcfg["val_every"] == 0 or step == tcfg["max_steps"]:
                result, (real, fake) = validate(ema, val_loader, tcfg, device, band_std)
                for key, value in result.items():
                    writer.add_scalar(f"val/{key}", value, step)
                improved = result["loss"] < best
                if improved:
                    best, stale = result["loss"], 0
                    checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"))
                else:
                    stale += 1
                checkpoint(last_path)
                log(f"[renderer] VAL step {step} | loss {result['loss']:.4f} | L1 {result['l1_db']:.2f} dB | "
                    f"frame_ratio {result['frame_ratio']:.2f} | best {best:.4f} | "
                    f"{'NEW BEST saved' if improved else f'no improvement {stale}/' + str(tcfg['patience'])}")
                export_curves(run_dir)
                sample = (to_global(real[:tcfg["sample_count"]]), to_global(fake[:tcfg["sample_count"]]))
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
