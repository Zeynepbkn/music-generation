"""Train the tag- and timing-conditioned token Transformer, with validation, listening samples and early stopping."""
import argparse
import math
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split, subsample_by_style, track_weights  # noqa: E402
from src.data.token_dataset import FRAME_RATE, TokenSequences, build_tag_vocab  # noqa: E402
from src.generate.render import TokenRenderer, mel_to_audio  # noqa: E402
from src.models.transformer import MusicTransformer, generate, token_loss  # noqa: E402
from src.eval.export_metrics import export_curves  # noqa: E402
from src.experiments import snapshot_code  # noqa: E402
from src.train.train_vqvae import Log, git_hash, learning_rate, load_config  # noqa: E402


def tag_ids(tags, vocab, max_tags):
    index = {t: i + 1 for i, t in enumerate(vocab)}
    missing = [t for t in tags if t not in index]
    if missing:
        raise ValueError(f"unknown tags {missing}")
    return torch.tensor([[index[t] for t in tags] + [0] * (max_tags - len(tags))])


@torch.no_grad()
def validate(model, loader, device, pad):
    """Loss with and without tags; the gap shows how much the model uses the tags."""
    model.eval()
    total = {"loss": 0.0, "uncond_loss": 0.0, "accuracy": 0.0}
    levels, batches = 0, 0
    for seq, tags, seconds in loader:
        seq, tags, seconds = seq.to(device), tags.to(device), seconds.to(device)
        inputs, target = seq[:, :, :-1], seq[:, :, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs, tags, seconds)
            uncond = model(inputs, torch.zeros_like(tags), seconds)
        loss, per_level = token_loss(logits, target, pad)
        mask = target != pad
        total["loss"] += float(loss)
        total["uncond_loss"] += float(token_loss(uncond, target, pad)[0])
        total["accuracy"] += float(((logits.argmax(dim=-1) == target) & mask).sum() / mask.sum())
        levels = levels + per_level.cpu()
        batches += 1
    model.train()
    result = {k: v / batches for k, v in total.items()}
    result["cond_gain"] = result["uncond_loss"] - result["loss"]
    return result, (levels / batches).tolist()


def save_samples(model, renderer, cfg, vocab, step, run_dir, writer, device):
    """Generate the opening seconds of a track for each prompt and render it with both systems."""
    tcfg = cfg["train"]
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    folder = os.path.join(run_dir, "samples", f"step_{step:07d}")
    os.makedirs(folder, exist_ok=True)
    model.eval()
    for i, (name, tags) in enumerate(tcfg["sample_prompts"].items()):
        generator = torch.Generator(device=device).manual_seed(i)
        tokens = generate(model, tag_ids(tags, vocab, cfg["data"]["max_tags"]).to(device),
                          round(tcfg["sample_seconds"] * FRAME_RATE), tcfg["cfg_scale"], tcfg["temperature"], tcfg["top_k"],
                          generator, tcfg["sample_total_seconds"])[0]
        np.save(os.path.join(folder, f"{name}_tokens.npy"), tokens.cpu().numpy().astype(np.uint16))
        for system in ("renderer", "decoder"):
            wav = mel_to_audio(renderer.render(tokens, system, seed=i), audio, tcfg["griffin_lim_iters"])
            sf.write(os.path.join(folder, f"{name}_{system}.wav"), wav, audio["sample_rate"], subtype="PCM_16")
            writer.add_audio(f"{system}/{name}", wav, step, sample_rate=audio["sample_rate"])
    model.train()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/transformer.yaml")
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
    fraction = cfg["data"].get("train_fraction", 1.0)
    if fraction < 1:  # learning-curve runs: the same share of every style, the list is kept with the run
        train_rows = subsample_by_style(train_rows, fraction, cfg["seed"])
        with open(os.path.join(run_dir, "train_tracks.csv"), "w", encoding="utf-8", newline="") as f:
            f.write("track_id,style,artist,duration\n")
            f.writelines(f"{r['track_id']},{r['style']},\"{r['artist']}\",{r['duration']}\n" for r in train_rows)
    val_rows = load_split(cfg["data"]["manifest"], "validation")
    last_path = os.path.join(run_dir, "checkpoints", "last.pt")
    state = torch.load(last_path, map_location=device, weights_only=False) if os.path.exists(last_path) else None
    vocab = (state["config"]["tag_vocab"] if state
             else build_tag_vocab(train_rows, cfg["data"]["min_tag_count"], cfg["data"].get("condition", "tags")))
    cfg["tag_vocab"] = vocab
    shape = (mcfg["levels"], mcfg["codebook_size"], mcfg["window"])
    train_set = TokenSequences(train_rows, cfg["data"], vocab, *shape, train=True)
    val_set = TokenSequences(val_rows, cfg["data"], vocab, *shape, train=False)
    weights = track_weights(train_rows, cfg["data"]["style_balance_power"], cfg["data"]["artist_balance_power"])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows) * 50, replacement=True)
    workers = cfg["data"]["workers"]
    train_loader = DataLoader(train_set, cfg["data"]["batch_size"], sampler=sampler, num_workers=workers, pin_memory=True,
                              drop_last=True, persistent_workers=workers > 0)
    val_loader = DataLoader(val_set, cfg["data"]["batch_size"], num_workers=min(2, workers), pin_memory=True)

    model = MusicTransformer(mcfg, len(vocab)).to(device)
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
    renderer = TokenRenderer(cfg["renderer_checkpoint"], device)

    params = sum(x.numel() for x in model.parameters())
    log(f"run={run_name} params={params / 1e6:.1f}M tags={len(vocab)} context={mcfg['window'] / FRAME_RATE:.1f}s "
        f"train={len(train_rows)} val={len(val_rows)} device={torch.cuda.get_device_name(0)}")
    if cfg["data"].get("pitch_shift"):
        log(f"pitch_shift prob={cfg['data']['pitch_shift']['prob']} copies={cfg['data']['pitch_shift']['token_dirs']}")
    for prereg in cfg.get("preregistration", []):
        import hashlib
        with open(prereg, "rb") as f:
            log(f"preregistration {prereg} sha256={hashlib.sha256(f.read()).hexdigest()}")
    writer =SummaryWriter(os.path.join(run_dir, "tensorboard"))
    pad = mcfg["codebook_size"]

    def checkpoint(path):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "best": best,
                    "stale": stale, "config": cfg}, path)

    model.train()
    meter = {"loss": 0.0, "n": 0}
    tick, tick_step = time.time(), step
    while step < tcfg["max_steps"] and stale < tcfg["patience"]:
        for seq, tags, seconds in train_loader:
            seq, tags, seconds = seq.to(device, non_blocking=True), tags.to(device, non_blocking=True), seconds.to(device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, tcfg)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(seq[:, :, :-1], tags, seconds)
            loss = token_loss(logits, seq[:, :, 1:], pad)[0]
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
                log(f"[transformer] step {step}/{tcfg['max_steps']} | loss {meter['loss'] / meter['n']:.4f} | "
                    f"{speed:.1f} it/s | GPU {memory:.1f} GB | ETA {eta_h:.1f}h")
                writer.add_scalar("train/loss", meter["loss"] / meter["n"], step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                meter = {"loss": 0.0, "n": 0}
                tick, tick_step = time.time(), step

            if step % tcfg["val_every"] == 0 or step == tcfg["max_steps"]:
                result, levels = validate(model, val_loader, device, pad)
                for key, value in result.items():
                    writer.add_scalar(f"val/{key}", value, step)
                improved = result["loss"] < best
                if improved:
                    best, stale = result["loss"], 0
                    checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"))
                else:
                    stale += 1
                checkpoint(last_path)
                log(f"[transformer] VAL step {step} | loss {result['loss']:.4f} | perplexity {math.exp(result['loss']):.0f} | "
                    f"uncond {result['uncond_loss']:.4f} | cond_gain {result['cond_gain']:.4f} | "
                    f"accuracy {result['accuracy']:.3f} | levels {'/'.join(f'{x:.2f}' for x in levels)} | best {best:.4f} | "
                    f"{'NEW BEST saved' if improved else f'no improvement {stale}/' + str(tcfg['patience'])}")
                export_curves(run_dir)
                if tcfg.get("save_samples", True):  # off in the Optuna size search, where only the loss is compared
                    save_samples(model, renderer, cfg, vocab, step, run_dir, writer, device)
                writer.flush()
                tick, tick_step = time.time(), step

            if step >= tcfg["max_steps"] or stale >= tcfg["patience"]:
                break

    checkpoint(last_path)
    log(f"finished at step {step}, best val loss {best:.4f}" + (" (early stopping)" if stale >= tcfg["patience"] else ""))
    writer.close()


if __name__ == "__main__":
    main()
