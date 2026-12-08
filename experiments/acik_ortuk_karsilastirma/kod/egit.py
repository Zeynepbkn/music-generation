"""acik_ortuk_karsilastirma v2b (on_kayit_karar_kurali.md §2): speed test and training. Copy of hibrit_v2_repa/kod/egit.py;
only paths, the code-test env names and the REPA wording differ (the loss itself is in model.py). Original:

hibrit_v2_repa, steps 2-3 (on_kayit_karar_kurali.md §2, §3): speed test and training.

--hiz-testi: 10 warm-up + 20 timed steps on random tensors of the real shape -> step time,
    max_steps = min(cap, floor(budget / step time)) -> hiz_testi.json (written before any training output exists).
Training: random 30 s windows (style/artist balanced) of normalised latents and the matching note rolls;
loss = flow MSE + repa_weight * REPA BCE; AdamW, warmup + cosine to min_lr_ratio, bf16, grad clip, 15 % null style.
EMA of the weights (decay ema_decay) is what validation, best.pt, the gate and all generation use.
Validation every val_every steps: EMA flow loss on the middle 30 s of every validation track, 4 fixed noise/t draws
(seed 1234), no CFG (decides best.pt and patience); EMA REPA BCE is logged only.
Collapse guard (§3): the 100-step mean training flow loss above collapse_ratio x its lowest value (after
collapse_after steps) at 3 consecutive logs -> reload last.pt (the state at the last validation), lr scale x 0.5;
more than max_rollbacks -> stop. last.pt is only written when the guard is not raised.
Short-run gate (§3) at the first validation after gate_hours: as hibrit v1 (10 clips, silent/NaN, PQ vs noise + 0.5).
Writes checkpoints/{best,last}.pt, egriler/*.csv, kisa_kapi/, uretim.log. Resumes from last.pt.
    tools/acestep_env/Scripts/python experiments/acik_ortuk_karsilastirma/kod/egit.py [--hiz-testi] [--kod-testi N]"""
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
from model import KEYS, LatentDiT, losses, sample  # noqa: E402
from ortak import EXP, ROOT, VAE_DIR, VAE_RATE, Log, prereg_sha  # noqa: E402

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
    flow_sum, repa_sum, n = 0.0, 0.0, 0
    for x, roll, style in loader:
        x, roll, style = x.to(device), roll.to(device), style.to(device)
        for _ in range(tcfg["val_draws"]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flow, repa = losses(model, x, roll, style, g)
            flow_sum += float(flow) * len(x)
            repa_sum += float(repa) * len(x)
            n += len(x)
    return flow_sum / n, repa_sum / n


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def short_gate(cfg, styles, stats, ema, device, log, out):
    """§3: 10 clips from the current best EMA, one per style (seed = style index); returns passes."""
    import soundfile as sf
    from audiobox_aesthetics.infer import initialize_predictor
    from diffusers import AutoencoderOobleck
    vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to(device).eval()
    mean = torch.tensor(stats["mean"], device=device)
    std = torch.tensor(stats["std"], device=device)
    os.makedirs(os.path.join(out, "gurultu_tabani"), exist_ok=True)
    scfg, frames, channels = cfg["sample"], cfg["data"]["window_frames"], cfg["model"]["latent_channels"]

    def decode_cut(z):
        with torch.no_grad():
            wav = vae.decode(z.T[None].float()).sample[0].float().cpu().numpy()
        return wav[:, int(scfg["cut"][0] * VAE_RATE):int(scfg["cut"][1] * VAE_RATE)]

    ema.eval()
    batch, noise_batch, bad = [], [], 0
    for i, style in enumerate(styles):
        g = torch.Generator(device=device).manual_seed(i)
        z = sample(ema, torch.tensor([i], device=device), frames, channels, scfg["steps"], scfg["cfg_scale"], g)[0]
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
               "PQ_needed": need, "PQ_per_style": dict(zip(styles, pq))}
    summary["passes"] = bad <= len(styles) // 2 and summary["PQ"] >= need
    with open(os.path.join(out, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    del vae, predictor
    torch.cuda.empty_cache()
    log(f"egit: short-run gate: silent/NaN {bad}/10, PQ {summary['PQ']:.3f}, noise {summary['PQ_noise_baseline']:.3f} "
        f"(needs >= {need:.3f}) -> {'PASS' if summary['passes'] else 'FAIL'}")
    return summary["passes"]


def speed_test(cfg, styles, device, log, path):
    model = LatentDiT(cfg["model"], len(styles), cfg["data"]["window_frames"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    b, frames, c = cfg["data"]["batch_size"], cfg["data"]["window_frames"], cfg["model"]["latent_channels"]
    x, roll = torch.randn(b, frames, c, device=device), torch.rand(b, frames, KEYS, device=device)
    style = torch.randint(0, len(styles), (b,), device=device)
    for i in range(30):
        if i == 10:
            torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            flow, repa = losses(model, x, roll, style)
        opt.zero_grad(set_to_none=True)
        (flow + cfg["train"]["repa_weight"] * repa).backward()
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
    p.add_argument("--kapi-adimi", type=int, help="on_kayit §9: run the short-run gate at the first validation at or "
                   "after this step instead of after gate_hours (the step hibrit_v2_repa was gated at)")
    p.add_argument("--kapi-durdurmaz", action="store_true", help="on_kayit §9: a failed short-run gate is recorded "
                   "but training continues (user decision)")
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
        if os.environ.get("V2B_TEST_COLLAPSE_RATIO"):  # code test of the rollback path only
            tcfg["collapse_ratio"] = float(os.environ["V2B_TEST_COLLAPSE_RATIO"])
        if os.environ.get("V2B_TEST_GATE"):  # code test of the short-run gate only
            tcfg["gate_hours"] = 0.0
    else:
        with open(speed_path, encoding="utf-8") as f:
            max_steps = json.load(f)["max_steps"]
    with open(os.path.join(dcfg["latent_dir"], "istatistik.json"), encoding="utf-8") as f:
        stats = json.load(f)
    train_rows = [r for r in load_split(dcfg["manifest"], "train") if not r.get("exclude_reason")]
    val_rows = [r for r in load_split(dcfg["manifest"], "validation") if not r.get("exclude_reason")]
    if args.kod_testi:  # only tracks whose note roll exists already
        ready = lambda r, s: os.path.exists(os.path.join(dcfg["roll_dir"], s, f"{r['track_id']}.npy"))  # noqa: E731
        train_rows = [r for r in train_rows if ready(r, "train")]
        val_rows = [r for r in val_rows if ready(r, "validation")][:16]
    weights = track_weights(train_rows, dcfg["style_balance_power"], dcfg["artist_balance_power"])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows) * 50, replacement=True)
    train_loader = DataLoader(Windows(train_rows, cfg, "train", styles, stats, True), dcfg["batch_size"],
                              sampler=sampler, num_workers=dcfg["workers"], pin_memory=True, drop_last=True,
                              persistent_workers=dcfg["workers"] > 0)
    val_loader = DataLoader(Windows(val_rows, cfg, "validation", styles, stats, False), dcfg["batch_size"],
                            num_workers=0)

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(curves, exist_ok=True)
    model = LatentDiT(cfg["model"], len(styles), dcfg["window_frames"]).to(device)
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
        if args.kapi_adimi and st["step"] < args.kapi_adimi:
            st["gate_done"] = False  # on_kayit §9: the gate is run again at --kapi-adimi
        log(f"egit: resumed at step {st['step']}, best {st['best']:.5f}, lr scale {st['lr_scale']}"
            + (f", short-run gate at step {args.kapi_adimi}" if args.kapi_adimi else ""))
    else:
        if not args.kod_testi:
            shutil.copytree(os.path.dirname(os.path.abspath(__file__)), os.path.join(out, "code"), dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__"))
        log(f"egit: preregistration sha256={prereg_sha()}; {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
            f"params, train {len(train_rows)} val {len(val_rows)}, max_steps {max_steps}, val every "
            f"{tcfg['val_every']}, patience {tcfg['patience']}")
        flow0, repa0 = validation(ema, val_loader, tcfg, device)
        append_csv(os.path.join(curves, "val_kaybi.csv"),
                   {"step": 0, "val_flow": round(flow0, 6), "val_repa": round(repa0, 6), "train_hours": 0.0})
        log(f"egit: step 0 val_flow {flow0:.5f} val_repa {repa0:.5f}")
        save(last)

    model.train()
    flow_meter, repa_meter, tick, raised = [], [], time.time(), 0
    while st["step"] < max_steps and st["stale"] < tcfg["patience"]:
        rolled_back = False
        for x, roll, style in train_loader:
            x, roll = x.to(device, non_blocking=True), roll.to(device, non_blocking=True)
            style = style.to(device, non_blocking=True)
            style = torch.where(torch.rand(len(style), device=device) < dcfg["null_condition_prob"],
                                torch.full_like(style, len(styles)), style)
            for group in opt.param_groups:
                group["lr"] = lr_at(st["step"], tcfg, max_steps) * st["lr_scale"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flow, repa = losses(model, x, roll, style)
            loss = flow + tcfg["repa_weight"] * repa
            if not torch.isfinite(loss):
                log(f"egit: non-finite loss at step {st['step']}, treated as a collapse")
                raised = 3
            else:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
                opt.step()
                ema_update(ema, model, tcfg["ema_decay"])
                st["step"] += 1
                flow_meter.append(float(flow.detach()))
                repa_meter.append(float(repa.detach()))
            if st["step"] % 100 == 0 and flow_meter:
                now = time.time()
                st["train_seconds"] += now - tick
                tick = now
                mean_flow = float(np.mean(flow_meter))
                append_csv(os.path.join(curves, "egitim_kaybi.csv"),
                           {"step": st["step"], "flow": round(mean_flow, 6), "repa": round(float(np.mean(repa_meter)), 6),
                            "lr": opt.param_groups[0]["lr"], "train_hours": round(st["train_seconds"] / 3600, 4)})
                flow_meter, repa_meter = [], []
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
                raised, flow_meter, repa_meter = 0, [], []
                log(f"egit: collapse guard at step {st_before} -> back to step {st['step']}, lr scale {st['lr_scale']} "
                    f"(rollback {rollbacks}/{tcfg['max_rollbacks']})")
                save(last)
                tick, rolled_back = time.time(), True
                break
            if st["step"] % tcfg["val_every"] == 0 or st["step"] == max_steps:
                vflow, vrepa = validation(ema, val_loader, tcfg, device)
                improved = vflow < st["best"]
                if improved:
                    st["best"], st["stale"] = vflow, 0
                    save(os.path.join(ckpt_dir, "best.pt"), full=False)
                else:
                    st["stale"] += 1
                append_csv(os.path.join(curves, "val_kaybi.csv"),
                           {"step": st["step"], "val_flow": round(vflow, 6), "val_repa": round(vrepa, 6),
                            "train_hours": round(st["train_seconds"] / 3600, 4)})
                status = "NEW BEST" if improved else f"no improvement {st['stale']}/{tcfg['patience']}"
                log(f"egit: step {st['step']}/{max_steps} val_flow {vflow:.5f} val_repa {vrepa:.5f} best "
                    f"{st['best']:.5f} {status} ({st['train_seconds'] / 3600:.2f} h)")
                gate_due = (st["step"] >= args.kapi_adimi if args.kapi_adimi
                            else st["train_seconds"] >= tcfg["gate_hours"] * 3600)
                if not st["gate_done"] and gate_due:
                    st["gate_done"] = True
                    best = LatentDiT(cfg["model"], len(styles), dcfg["window_frames"]).to(device)
                    best.load_state_dict(torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=device,
                                                    weights_only=False)["ema"])
                    passes = short_gate(cfg, styles, stats, best, device, log, gate_dir)
                    del best
                    torch.cuda.empty_cache()
                    if not passes and args.kapi_durdurmaz:
                        log("egit: short-run gate FAIL recorded; training continues (on_kayit §9, user decision)")
                    elif not passes:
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
