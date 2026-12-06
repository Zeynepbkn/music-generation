"""asama1_seslestirici: speed test and training (on_kayit_karar_kurali.md §2, §3; PLAN.md §4.4).

--hiz-testi: 10 warm-up + 20 timed steps on random tensors of the real shape -> step time,
    max_steps = min(cap, floor(budget / step time)) -> hiz_testi.json.
Training: random 30 s windows (style/artist balanced) of normalised latents and the matching note rolls (input);
loss = flow MSE; AdamW, warmup + cosine to min_lr_ratio, bf16, grad clip. Condition dropout per sample: style and notes
both null with null_both_prob, otherwise style null with null_style_prob and notes null with null_notes_prob,
independently. EMA (ema_decay) is what validation, best.pt, the gate and all generation use.
Validation every val_every steps: EMA flow loss on the middle 30 s of every validation track WITH its notes and style,
4 fixed noise/t draws (seed 1234), no CFG (decides best.pt and patience).
Collapse guard and short-run gate as hibrit_v2_repa; the gate's 10 clips use the notes of each style's first
measurement track (ortak.measure_tracks, <style>_0), seed = style index.
Writes checkpoints/{best,last}.pt, egriler/*.csv, kisa_kapi/, uretim.log. Resumes from last.pt.
    tools/acestep_env/Scripts/python experiments/iki_asamali_zincir/asama1_seslestirici/kod/egit.py [--hiz-testi]"""
import argparse
import copy
import csv
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import KEYS, NoteDiT, losses, sample  # noqa: E402
from ortak import EXP, ROLLS, ROOT, VAE_DIR, VAE_RATE, Log, measure_tracks, prereg_sha, window_start  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split, track_weights  # noqa: E402


class Windows(Dataset):
    """Random (train) or middle (validation) windows: normalised latents, note roll in [0, 1], style index."""

    def __init__(self, rows, cfg, split, styles, stats, train):
        d = cfg["data"]
        self.lat = [os.path.join(d["latent_dir"], split, f"{r['track_id']}.npy") for r in rows]
        self.roll = [os.path.join(d["roll_dir"], split, f"{r['track_id']}.npy") for r in rows]
        self.style = [styles.index(r["style"]) for r in rows]
        self.frames, self.train = d["window_frames"], train
        self.mean = np.array(stats["mean"], np.float32)
        self.std = np.array(stats["std"], np.float32)

    def __len__(self):
        return len(self.lat)

    def __getitem__(self, i):
        z = np.load(self.lat[i], mmap_mode="r")
        r = np.load(self.roll[i], mmap_mode="r")
        if len(r) != len(z):
            raise ValueError(f"{self.roll[i]}: {len(r)} roll frames, {len(z)} latent frames")
        spare = len(z) - self.frames
        if spare < 0:
            raise ValueError(f"{self.lat[i]}: only {len(z)} frames")
        start = random.randint(0, spare) if self.train else spare // 2
        x = (np.asarray(z[start:start + self.frames], np.float32) - self.mean) / self.std
        y = np.asarray(r[start:start + self.frames], np.float32) / 255.0
        return torch.from_numpy(x), torch.from_numpy(y), self.style[i]


def drop_conditions(style, n_styles, dcfg):
    """Per-sample condition dropout (on_kayit §2): returns (style with nulls, keep_notes)."""
    b, device = len(style), style.device
    both = torch.rand(b, device=device) < dcfg["null_both_prob"]
    drop_style = both | (torch.rand(b, device=device) < dcfg["null_style_prob"])
    drop_notes = both | (torch.rand(b, device=device) < dcfg["null_notes_prob"])
    return torch.where(drop_style, torch.full_like(style, n_styles), style), ~drop_notes


def lr_at(step, tcfg, max_steps):
    if step < tcfg["warmup_steps"]:
        return tcfg["lr"] * (step + 1) / tcfg["warmup_steps"]
    progress = min(1.0, (step - tcfg["warmup_steps"]) / max(1, max_steps - tcfg["warmup_steps"]))
    floor = tcfg["min_lr_ratio"]
    return tcfg["lr"] * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def ema_update(ema, model, decay):
    e, m = list(ema.parameters()), list(model.parameters())
    torch._foreach_mul_(e, decay)
    torch._foreach_add_(e, m, alpha=1 - decay)


@torch.no_grad()
def validation(model, loader, tcfg, device):
    model.eval()
    g = torch.Generator(device=device).manual_seed(tcfg["val_seed"])
    total, n = 0.0, 0
    for x, roll, style in loader:
        x, roll, style = x.to(device), roll.to(device), style.to(device)
        keep = torch.ones(len(x), dtype=torch.bool, device=device)
        for _ in range(tcfg["val_draws"]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flow = losses(model, x, roll, style, keep, g)
            total += float(flow) * len(x)
            n += len(x)
    return total / n


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def middle_roll(track_id, frames):
    start = window_start(track_id)
    r = np.load(os.path.join(ROLLS, "validation", f"{track_id}.npy"), mmap_mode="r")
    return torch.from_numpy(np.asarray(r[start:start + frames], np.float32) / 255.0)


def short_gate(cfg, styles, stats, ema, device, log, out):
    """§3: 10 clips from the current best EMA, one per style (notes of <style>_0, seed = style index)."""
    import soundfile as sf
    from audiobox_aesthetics.infer import initialize_predictor
    from diffusers import AutoencoderOobleck
    vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to(device).eval()
    mean = torch.tensor(stats["mean"], device=device)
    std = torch.tensor(stats["std"], device=device)
    os.makedirs(out, exist_ok=True)
    scfg, frames, channels = cfg["sample"], cfg["data"]["window_frames"], cfg["model"]["latent_channels"]
    first = {m["style"]: m["track_id"] for m in measure_tracks(styles) if m["name"] == f"{m['style']}_0"}

    def decode_cut(z):
        with torch.no_grad():
            wav = vae.decode(z.T[None].float()).sample[0].float().cpu().numpy()
        return wav[:, int(scfg["cut"][0] * VAE_RATE):int(scfg["cut"][1] * VAE_RATE)]

    ema.eval()
    batch, noise_batch, bad = [], [], 0
    for i, style in enumerate(styles):
        g = torch.Generator(device=device).manual_seed(i)
        roll = middle_roll(first[style], frames)[None].to(device)
        z = sample(ema, torch.tensor([i], device=device), roll, channels, scfg["steps"], scfg["cfg_scale"], g)[0]
        cut = decode_cut(z * std + mean)
        if not np.isfinite(cut).all() or np.abs(cut).max() < 1e-3:
            bad += 1
            cut = np.nan_to_num(cut)
        sf.write(os.path.join(out, f"{style}.wav"), np.clip(cut, -1, 1).T, VAE_RATE, subtype="PCM_16")
        batch.append({"path": torch.from_numpy(np.clip(cut, -1, 1).copy()).float(), "sample_rate": VAE_RATE})
        g = torch.Generator(device=device).manual_seed(i)
        noise = torch.randn(1, frames, channels, device=device, generator=g)[0] * std + mean
        cut = np.nan_to_num(decode_cut(noise))
        noise_batch.append({"path": torch.from_numpy(np.clip(cut, -1, 1).copy()).float(), "sample_rate": VAE_RATE})
    predictor = initialize_predictor()
    pq = [row["PQ"] for row in predictor.forward(batch)]
    noise_pq = [row["PQ"] for row in predictor.forward(noise_batch)]
    need = max(cfg["train"]["gate_min_pq"], float(np.mean(noise_pq)) + cfg["train"]["gate_noise_margin"])
    summary = {"silent_or_nan": bad, "PQ": float(np.mean(pq)), "PQ_noise_baseline": float(np.mean(noise_pq)),
               "PQ_needed": need, "PQ_per_style": dict(zip(styles, pq)), "note_tracks": first}
    summary["passes"] = bad <= len(styles) // 2 and summary["PQ"] >= need
    with open(os.path.join(out, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    del vae, predictor
    torch.cuda.empty_cache()
    log(f"egit: short-run gate: silent/NaN {bad}/10, PQ {summary['PQ']:.3f}, noise {summary['PQ_noise_baseline']:.3f} "
        f"(needs >= {need:.3f}) -> {'PASS' if summary['passes'] else 'FAIL'}")
    return summary["passes"]


def speed_test(cfg, styles, device, log, path):
    model = NoteDiT(cfg["model"], len(styles), cfg["data"]["window_frames"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    b, frames, c = cfg["data"]["batch_size"], cfg["data"]["window_frames"], cfg["model"]["latent_channels"]
    x, roll = torch.randn(b, frames, c, device=device), torch.rand(b, frames, KEYS, device=device)
    style = torch.randint(0, len(styles), (b,), device=device)
    keep = torch.ones(b, dtype=torch.bool, device=device)
    for i in range(30):
        if i == 10:
            torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            flow = losses(model, x, roll, style, keep)
        opt.zero_grad(set_to_none=True)
        flow.backward()
        opt.step()
    torch.cuda.synchronize()
    step_s = (time.perf_counter() - start) / 20 * 1.05  # +5 % for EMA and data loading
    tcfg = cfg["train"]
    max_steps = min(tcfg["max_steps_cap"], math.floor(tcfg["budget_hours"] * 3600 / step_s))
    params = sum(p.numel() for p in model.parameters())
    result = {"params_M": params / 1e6, "step_seconds": step_s, "max_steps": max_steps,
              "gpu_GB": torch.cuda.max_memory_allocated() / 1e9, "device": torch.cuda.get_device_name(0)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log(f"egit: speed test {params / 1e6:.1f}M params, {step_s:.3f} s/step, GPU {result['gpu_GB']:.1f} GB -> "
        f"max_steps = min({tcfg['max_steps_cap']}, floor({tcfg['budget_hours']} h / step)) = {max_steps}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hiz-testi", action="store_true")
    p.add_argument("--kod-testi", type=int, help="code test only: N steps, val every N/2, into scratch folder --cikti")
    p.add_argument("--cikti", default=EXP)
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    styles, device = cfg["styles"], torch.device("cuda")
    tcfg, dcfg = cfg["train"], cfg["data"]
    out = args.cikti
    ckpt_dir, curves, gate_dir = (os.path.join(out, x) for x in ("checkpoints", "egriler", "kisa_kapi"))
    speed_path = os.path.join(out, "hiz_testi.json")
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if args.hiz_testi:
        speed_test(cfg, styles, device, log, speed_path)
        return

    if args.kod_testi:
        max_steps = args.kod_testi
        tcfg = dict(tcfg, val_every=max(2, args.kod_testi // 2), warmup_steps=2, collapse_after=0, gate_hours=1e9)
        if os.environ.get("ASAMA1_TEST_COLLAPSE_RATIO"):  # code test of the rollback path only
            tcfg["collapse_ratio"] = float(os.environ["ASAMA1_TEST_COLLAPSE_RATIO"])
        if os.environ.get("ASAMA1_TEST_GATE"):  # code test of the short-run gate only
            tcfg["gate_hours"] = 0.0
    else:
        with open(speed_path, encoding="utf-8") as f:
            max_steps = json.load(f)["max_steps"]
    with open(os.path.join(dcfg["latent_dir"], "istatistik.json"), encoding="utf-8") as f:
        stats = json.load(f)
    train_rows = [r for r in load_split(dcfg["manifest"], "train") if not r.get("exclude_reason")]
    val_rows = [r for r in load_split(dcfg["manifest"], "validation") if not r.get("exclude_reason")]
    if args.kod_testi:
        val_rows = val_rows[:16]
    weights = track_weights(train_rows, dcfg["style_balance_power"], dcfg["artist_balance_power"])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows) * 50, replacement=True)
    train_loader = DataLoader(Windows(train_rows, cfg, "train", styles, stats, True), dcfg["batch_size"],
                              sampler=sampler, num_workers=dcfg["workers"], pin_memory=True, drop_last=True,
                              persistent_workers=dcfg["workers"] > 0)
    val_loader = DataLoader(Windows(val_rows, cfg, "validation", styles, stats, False), dcfg["batch_size"],
                            num_workers=0)

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(curves, exist_ok=True)
    model = NoteDiT(cfg["model"], len(styles), dcfg["window_frames"]).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], betas=tuple(tcfg["betas"]),
                            weight_decay=tcfg["weight_decay"])
    st = {"step": 0, "best": math.inf, "stale": 0, "train_seconds": 0.0, "gate_done": False, "lr_scale": 1.0,
          "rollbacks": 0, "loss_floor": math.inf}
    last = os.path.join(ckpt_dir, "last.pt")

    def save(path, full=True):
        state = {"ema": ema.state_dict(), "config": cfg, **st}
        if full:
            state.update(model=model.state_dict(), optimizer=opt.state_dict())
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load_last():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        for k in st:
            st[k] = state[k]

    if os.path.exists(last):
        load_last()
        log(f"egit: resumed at step {st['step']}, best {st['best']:.5f}, lr scale {st['lr_scale']}")
    else:
        if not args.kod_testi:
            shutil.copytree(os.path.dirname(os.path.abspath(__file__)), os.path.join(out, "code"), dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__"))
        log(f"egit: preregistration sha256={prereg_sha()}; {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
            f"params (random start), train {len(train_rows)} val {len(val_rows)}, max_steps {max_steps}, val every "
            f"{tcfg['val_every']}, patience {tcfg['patience']}")
        flow0 = validation(ema, val_loader, tcfg, device)
        append_csv(os.path.join(curves, "val_kaybi.csv"), {"step": 0, "val_flow": round(flow0, 6), "train_hours": 0.0})
        log(f"egit: step 0 val_flow {flow0:.5f}")
        save(last)

    model.train()
    meter, tick, raised = [], time.time(), 0
    while st["step"] < max_steps and st["stale"] < tcfg["patience"]:
        rolled_back = False
        for x, roll, style in train_loader:
            x, roll = x.to(device, non_blocking=True), roll.to(device, non_blocking=True)
            style, keep = drop_conditions(style.to(device, non_blocking=True), len(styles), dcfg)
            for group in opt.param_groups:
                group["lr"] = lr_at(st["step"], tcfg, max_steps) * st["lr_scale"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flow = losses(model, x, roll, style, keep)
            if not torch.isfinite(flow):
                log(f"egit: non-finite loss at step {st['step']}, treated as a collapse")
                raised = 3
            else:
                opt.zero_grad(set_to_none=True)
                flow.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
                opt.step()
                ema_update(ema, model, tcfg["ema_decay"])
                st["step"] += 1
                meter.append(float(flow.detach()))
            if st["step"] % 100 == 0 and meter:
                now = time.time()
                st["train_seconds"] += now - tick
                tick = now
                mean_flow = float(np.mean(meter))
                append_csv(os.path.join(curves, "egitim_kaybi.csv"),
                           {"step": st["step"], "flow": round(mean_flow, 6), "lr": opt.param_groups[0]["lr"],
                            "train_hours": round(st["train_seconds"] / 3600, 4)})
                meter = []
                if st["step"] > tcfg["collapse_after"]:
                    if mean_flow > tcfg["collapse_ratio"] * st["loss_floor"]:
                        raised += 1
                    else:
                        raised = 0
                        st["loss_floor"] = min(st["loss_floor"], mean_flow)
            if raised >= 3:
                st_before = st["step"]
                if st["rollbacks"] >= tcfg["max_rollbacks"]:
                    log(f"egit: collapse at step {st_before} after {st['rollbacks']} rollbacks -> stop (§3)")
                    raise SystemExit(4)
                rollbacks = st["rollbacks"] + 1
                load_last()
                st["rollbacks"], st["lr_scale"] = rollbacks, st["lr_scale"] * 0.5
                raised, meter = 0, []
                log(f"egit: collapse guard at step {st_before} -> back to step {st['step']}, lr scale {st['lr_scale']} "
                    f"(rollback {rollbacks}/{tcfg['max_rollbacks']})")
                save(last)
                tick, rolled_back = time.time(), True
                break
            if st["step"] % tcfg["val_every"] == 0 or st["step"] == max_steps:
                vflow = validation(ema, val_loader, tcfg, device)
                improved = vflow < st["best"]
                if improved:
                    st["best"], st["stale"] = vflow, 0
                    save(os.path.join(ckpt_dir, "best.pt"), full=False)
                else:
                    st["stale"] += 1
                append_csv(os.path.join(curves, "val_kaybi.csv"),
                           {"step": st["step"], "val_flow": round(vflow, 6),
                            "train_hours": round(st["train_seconds"] / 3600, 4)})
                status = "NEW BEST" if improved else f"no improvement {st['stale']}/{tcfg['patience']}"
                log(f"egit: step {st['step']}/{max_steps} val_flow {vflow:.5f} best {st['best']:.5f} {status} "
                    f"({st['train_seconds'] / 3600:.2f} h)")
                if not st["gate_done"] and st["train_seconds"] >= tcfg["gate_hours"] * 3600:
                    st["gate_done"] = True
                    best = NoteDiT(cfg["model"], len(styles), dcfg["window_frames"]).to(device)
                    best.load_state_dict(torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=device,
                                                    weights_only=False)["ema"])
                    passes = short_gate(cfg, styles, stats, best, device, log, gate_dir)
                    del best
                    torch.cuda.empty_cache()
                    if not passes:
                        save(last)
                        log("egit: decision 'kisa denemede basarisiz', training stopped (§3)")
                        raise SystemExit(3)
                if raised == 0:
                    save(last)
                tick = time.time()  # validation and the gate are not training time
            if st["step"] >= max_steps or st["stale"] >= tcfg["patience"]:
                break
        if rolled_back:
            continue
    log(f"egit: done at step {st['step']}, best val_flow {st['best']:.5f}, rollbacks {st['rollbacks']}, "
        f"{'early stop' if st['stale'] >= tcfg['patience'] else 'max_steps reached'}")


if __name__ == "__main__":
    main()
