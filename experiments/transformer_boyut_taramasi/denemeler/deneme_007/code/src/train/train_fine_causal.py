"""Train stage 2, second design (src/models/fine_causal.py): levels 1-3 left to right, seeing all of level 0.

Validation is the same as transformer_style10's (start/middle/end window of every validation track, teacher forcing),
restricted to levels 1-3, so the per-level losses can be read against its 5.42 / 5.67 / 5.97 directly; the only
difference in the task is that this model also sees level 0's future. The SHA-256 of every pre-registration file is
written to train.log before the first step.
"""
import argparse
import hashlib
import math
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split, track_weights  # noqa: E402
from src.data.token_dataset import FRAME_RATE, build_tag_vocab, delayed_window, track_tags  # noqa: E402
from src.eval.export_metrics import export_curves  # noqa: E402
from src.experiments import snapshot_code  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.fine_causal import FineCausal, generate_fine  # noqa: E402
from src.models.transformer import token_loss  # noqa: E402
from src.train.train_fine_filler import pick_sample_tracks  # noqa: E402
from src.train.train_vqvae import Log, git_hash, learning_rate, load_config  # noqa: E402


class FineWindows(Dataset):
    """Delayed levels 1-3 (W + 1 columns) and the level-0 frames the encoder sees for them, with the style tag."""

    def __init__(self, rows, cfg, vocab, window, size, train):
        index = {t: i + 1 for i, t in enumerate(vocab)}
        self.ids = [r["track_id"] for r in rows]
        self.tags = [[index[t] for t in track_tags(r, cfg["condition"]) if t in index][:1] or [0] for r in rows]
        self.token_dir, self.window, self.train = cfg["token_dir"], window, train
        self.edge_prob, self.null_prob = cfg["edge_crop_prob"], cfg["null_condition_prob"]
        self.pad, self.bos = size, size + 1

    def __len__(self):
        return len(self.ids) if self.train else 3 * len(self.ids)

    def __getitem__(self, index):
        track = index if self.train else index // 3
        tokens = np.load(os.path.join(self.token_dir, f"{self.ids[track]}.npy"), mmap_mode="r")
        fine = tokens[1:]
        last = tokens.shape[1] + fine.shape[0] - 1 - self.window
        if self.train:
            draw = torch.rand(()).item()
            start = 0 if draw < self.edge_prob else last if draw < 2 * self.edge_prob else int(torch.randint(0, last + 1, ()))
        else:
            start = (0, last // 2, last)[index % 3]
        seq = delayed_window(fine, start, self.window + 1, self.pad, self.bos)
        coarse = np.full(self.window, self.pad, dtype=np.int64)
        part = np.array(tokens[0, start:start + self.window], dtype=np.int64)
        coarse[:len(part)] = part
        tag = self.tags[track]
        if self.train and torch.rand(()).item() < self.null_prob:
            tag = [0]
        return torch.from_numpy(seq), torch.from_numpy(coarse), torch.tensor(tag)


def step_logits(model, seq, coarse, tags):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(seq[:, :, :-1], model.encode(coarse), tags)


@torch.no_grad()
def validate(model, loader, device, pad):
    model.eval()
    loss_sum, acc_sum, levels, batches = 0.0, 0.0, 0, 0
    for seq, coarse, tags in loader:
        seq, coarse, tags = seq.to(device), coarse.to(device), tags.to(device)
        logits = step_logits(model, seq, coarse, tags)
        target = seq[:, :, 1:]
        loss, per_level = token_loss(logits, target, pad)
        mask = target != pad
        loss_sum += float(loss)
        acc_sum += float(((logits.argmax(dim=-1) == target) & mask).sum() / mask.sum())
        levels = levels + per_level.cpu()
        batches += 1
    model.train()
    return loss_sum / batches, acc_sum / batches, (levels / batches).tolist()


def save_samples(model, renderer, vocos, tracks, cfg, vocab, step, run_dir, writer, device):
    """Middle 30 s of each sample track: level 0 real, levels 1-3 sampled. The all-real version is written once."""
    scfg, frames = cfg["sampling"], round(30 * FRAME_RATE)
    index = {t: i + 1 for i, t in enumerate(vocab)}
    folder = os.path.join(run_dir, "samples", f"step_{step:07d}")
    real_folder = os.path.join(run_dir, "samples", "gercek_referans")
    os.makedirs(folder, exist_ok=True)
    os.makedirs(real_folder, exist_ok=True)
    model.eval()
    for i, r in enumerate(tracks):
        t = np.load(os.path.join(cfg["data"]["token_dir"], f"{r['track_id']}.npy")).astype(np.int64)
        start = (t.shape[1] - frames) // 2
        real = torch.from_numpy(t[:, start:start + frames]).to(device)
        tags = torch.tensor([[index[f"genre:{r['style']}"]]], device=device)
        gen = torch.Generator(device=device).manual_seed(i)
        tokens = generate_fine(model, real[None, 0], tags, scfg["cfg_scale"], scfg["temperature"], scfg["top_k"], gen)[0]
        name = f"{r['style']}_{r['track_id']}"
        wav = vocos(renderer.render(tokens, "renderer", seed=0))
        sf.write(os.path.join(folder, f"{name}_kaba_gercek_yeni_model.wav"), wav, 22050, subtype="PCM_16")
        writer.add_audio(f"samples/{name}", wav, step, sample_rate=22050)
        real_path = os.path.join(real_folder, f"{name}_gercek.wav")
        if not os.path.exists(real_path):
            sf.write(real_path, vocos(renderer.render(real, "renderer", seed=0)), 22050, subtype="PCM_16")
    model.train()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fine_causal.yaml")
    p.add_argument("--run-name")
    p.add_argument("--set", nargs="*", default=[], help="overrides such as train.max_steps=8000")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    run_name = args.run_name or cfg["run_name"]
    run_dir = os.path.join(cfg["out_dir"], run_name)
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    log = Log(os.path.join(run_dir, "train.log"))
    tcfg, mcfg = cfg["train"], cfg["model"]

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    train_rows = load_split(cfg["data"]["manifest"], "train")
    val_rows = load_split(cfg["data"]["manifest"], "validation")
    last_path = os.path.join(run_dir, "checkpoints", "last.pt")
    state = torch.load(last_path, map_location=device, weights_only=False) if os.path.exists(last_path) else None
    vocab = state["config"]["tag_vocab"] if state else build_tag_vocab(train_rows, 1, cfg["data"]["condition"])
    cfg["tag_vocab"] = vocab
    size = mcfg["codebook_size"]
    train_set = FineWindows(train_rows, cfg["data"], vocab, mcfg["window"], size, train=True)
    val_set = FineWindows(val_rows, cfg["data"], vocab, mcfg["window"], size, train=False)
    weights = track_weights(train_rows, cfg["data"]["style_balance_power"], cfg["data"]["artist_balance_power"])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows) * 50, replacement=True)
    workers = cfg["data"]["workers"]
    train_loader = DataLoader(train_set, cfg["data"]["batch_size"], sampler=sampler, num_workers=workers, pin_memory=True,
                              drop_last=True, persistent_workers=workers > 0)
    val_loader = DataLoader(val_set, cfg["data"]["batch_size"], num_workers=min(2, workers), pin_memory=True)

    model = FineCausal(mcfg, len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], betas=(0.9, 0.95), weight_decay=tcfg["weight_decay"])
    step, best, stale = 0, math.inf, 0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best, stale = state["step"], state["best"], state["stale"]
        log(f"resumed from step {step}, best {best:.4f}")
    else:
        snapshot_code(run_dir)
        with open(os.path.join(run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump({**cfg, "git_hash": git_hash(), "torch": str(torch.__version__)}, f, sort_keys=False)
    for prereg in cfg.get("preregistration", []):
        with open(prereg, "rb") as f:
            log(f"preregistration {prereg} sha256={hashlib.sha256(f.read()).hexdigest()}")
    renderer = TokenRenderer(cfg["renderer_checkpoint"], device)
    vocos = VocosVocoder(device=device)
    sample_tracks = pick_sample_tracks(val_rows, tcfg["sample_styles"], cfg["seed"])

    params = sum(x.numel() for x in model.parameters())
    log(f"run={run_name} params={params / 1e6:.1f}M tags={len(vocab)} window={mcfg['window'] / FRAME_RATE:.1f}s "
        f"train={len(train_rows)} val={len(val_rows)} device={torch.cuda.get_device_name(0)}")
    writer = SummaryWriter(os.path.join(run_dir, "tensorboard"))

    def checkpoint(path):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "best": best,
                    "stale": stale, "config": cfg}, path)

    model.train()
    meter = {"loss": 0.0, "n": 0}
    tick, tick_step = time.time(), step
    while step < tcfg["max_steps"] and stale < tcfg["patience"]:
        for seq, coarse, tags in train_loader:
            seq, coarse, tags = (x.to(device, non_blocking=True) for x in (seq, coarse, tags))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, tcfg)
            loss = token_loss(step_logits(model, seq, coarse, tags), seq[:, :, 1:], size)[0]
            if not torch.isfinite(loss):
                log(f"ERROR non-finite loss at step {step}, stopping")
                raise SystemExit(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            optimizer.step()
            step += 1
            meter["loss"] += float(loss.detach())
            meter["n"] += 1

            if step % tcfg["log_every"] == 0:
                speed = (step - tick_step) / max(1e-6, time.time() - tick)
                eta_h = (tcfg["max_steps"] - step) / max(1e-6, speed) / 3600
                memory = torch.cuda.max_memory_allocated() / 1e9
                log(f"[finecausal] step {step}/{tcfg['max_steps']} | loss {meter['loss'] / meter['n']:.4f} | "
                    f"{speed:.1f} it/s | GPU {memory:.1f} GB | ETA {eta_h:.1f}h")
                writer.add_scalar("train/loss", meter["loss"] / meter["n"], step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                meter = {"loss": 0.0, "n": 0}
                tick, tick_step = time.time(), step

            if step % tcfg["val_every"] == 0 or step == tcfg["max_steps"]:
                loss_v, acc, levels = validate(model, val_loader, device, size)
                writer.add_scalar("val/loss", loss_v, step)
                for k, v in enumerate(levels, start=1):
                    writer.add_scalar(f"val/level{k}", v, step)
                improved = loss_v < best
                if improved:
                    best, stale = loss_v, 0
                    checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"))
                else:
                    stale += 1
                checkpoint(last_path)
                log(f"[finecausal] VAL step {step} | loss {loss_v:.4f} | levels {'/'.join(f'{x:.3f}' for x in levels)} | "
                    f"accuracy {acc:.3f} | best {best:.4f} | "
                    f"{'NEW BEST saved' if improved else f'no improvement {stale}/' + str(tcfg['patience'])}")
                export_curves(run_dir)
                save_samples(model, renderer, vocos, sample_tracks, cfg, vocab, step, run_dir, writer, device)
                writer.flush()
                tick, tick_step = time.time(), step

            if step >= tcfg["max_steps"] or stale >= tcfg["patience"]:
                break

    checkpoint(last_path)
    log(f"finished at step {step}, best val loss {best:.4f}" + (" (early stopping)" if stale >= tcfg["patience"] else ""))
    writer.close()


if __name__ == "__main__":
    main()
