"""asama2_besteci: roll statistics, speed test and training (on_kayit_karar_kurali.md §2, §3).

Roll statistics (first run only): per-key mean and std of every frame of every train roll (values / 255) ->
rulo_istatistik.json; std is floored at 1e-3 only to avoid a division by zero.
--hiz-testi: 10 warm-up + 20 timed steps -> step time, max_steps = min(cap, floor(budget / step time)) -> hiz_testi.json.
Training: random 30 s windows (style/artist balanced) of the per-key normalised rolls; loss = flow MSE; style dropped
with null_style_prob; AdamW, warmup + cosine, bf16, grad clip, EMA. Validation every val_every steps: EMA flow loss on
the middle 30 s of every validation track with its style, 4 fixed noise/t draws (seed 1234), no CFG.
Collapse guard as asama1. Checks during training (§3, version 2): 10 composer rolls (one per style, seed = style
index) and the whole chain (sesleştirici seed = style index, frozen asama1 sesleştirici + ACE VAE); continuity =
rulo_olc.sureklilik of the kept 20 s.
- step 0 (before training): continuity of the untrained composer's 10 rolls -> kisa_kapi_0/ (reference).
- "is it learning?" check every check_hours of pure training (first validation after 12 h, and at the end): needs the
  median continuity of the 10 rolls above the highest untrained value -> kontrol_<hours>s/. Fail -> stop.
  The sound part (silent/NaN, Audiobox PQ vs decoded noise) and the real-level share are reported only.
Monitoring (reported only, never decides): at every validation the EMA composer's 10 check rolls (same seeds) ->
continuity median/min/max and real-level count -> egriler/sureklilik.csv.
No quality threshold during training: quality is decided by the listening (§5-§8).
Writes rulo_istatistik.json, hiz_testi.json, checkpoints/{best,last}.pt, egriler/*.csv, kisa_kapi_0/,
kontrol_<hours>s/, uretim.log.
    tools/acestep_env/Scripts/python experiments/iki_asamali_zincir/asama2_besteci/kod/egit.py [--hiz-testi]"""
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
from ortak2 import EXP2, ROOT, VAE_RATE, Log, prereg_sha  # noqa: E402
from besteci_model import RollDiT, losses, sample, to_roll  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split, track_weights  # noqa: E402


def roll_stats(rows, roll_dir, path, log):
    total = np.zeros(88)
    square = np.zeros(88)
    n = 0
    for r in rows:
        x = np.load(os.path.join(roll_dir, "train", f"{r['track_id']}.npy")).astype(np.float64) / 255.0
        total += x.sum(0)
        square += (x * x).sum(0)
        n += len(x)
    mean = total / n
    std = np.sqrt(np.maximum(square / n - mean * mean, 0))
    floored = int((std < 1e-3).sum())
    std = np.maximum(std, 1e-3)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist(), "frames": n, "tracks": len(rows),
                   "std_floored_keys": floored}, f, indent=2)
    log(f"egit: roll statistics of {len(rows)} train tracks, {n} frames: mean {mean.mean():.4f}, std range "
        f"{std.min():.4f}-{std.max():.4f}, {floored} keys floored")


class Windows(Dataset):
    def __init__(self, rows, cfg, split, styles, stats, train):
        d = cfg["data"]
        self.roll = [os.path.join(d["roll_dir"], split, f"{r['track_id']}.npy") for r in rows]
        self.style = [styles.index(r["style"]) for r in rows]
        self.frames, self.train = d["window_frames"], train
        self.mean = np.array(stats["mean"], np.float32)
        self.std = np.array(stats["std"], np.float32)

    def __len__(self):
        return len(self.roll)

    def __getitem__(self, i):
        r = np.load(self.roll[i], mmap_mode="r")
        spare = len(r) - self.frames
        if spare < 0:
            raise ValueError(f"{self.roll[i]}: only {len(r)} frames")
        start = random.randint(0, spare) if self.train else spare // 2  # = ortak.window_start for validation
        x = (np.asarray(r[start:start + self.frames], np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(x), self.style[i]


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
    for x, style in loader:
        x, style = x.to(device), style.to(device)
        for _ in range(tcfg["val_draws"]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flow = losses(model, x, style, g)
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


def compose_check_rolls(cfg, styles, stats, ema, device, out):
    """The 10 check rolls (seed = style index) -> out/<style>.npy; returns {style: roll in [0, 1]}."""
    mean = torch.tensor(stats["mean"], device=device)
    std = torch.tensor(stats["std"], device=device)
    os.makedirs(out, exist_ok=True)
    s = cfg["sample"]
    ema.eval()
    rolls = {}
    for i, style in enumerate(styles):
        g = torch.Generator(device=device).manual_seed(i)
        x = sample(ema, torch.tensor([i], device=device), cfg["data"]["window_frames"], s["steps"], s["cfg_scale"], g)
        roll = to_roll(x, mean, std)[0]
        np.save(os.path.join(out, f"{style}.npy"), np.round(roll.cpu().numpy() * 255).astype(np.uint8))
        rolls[style] = roll
    return rolls


_REAL_LEVEL = []


def continuity(styles, out):
    """sureklilik of the saved check rolls (kept 20 s), the median, and how many reach the real level."""
    from rulo_olc import FIRST, LAST, sureklilik, val_sureklilik
    cont = {st: sureklilik(np.load(os.path.join(out, f"{st}.npy")).astype(np.float32)[FIRST:LAST] / 255.0)
            for st in styles}
    if not _REAL_LEVEL:
        _REAL_LEVEL.append(float(np.percentile(val_sureklilik(), 1)))
    real = _REAL_LEVEL[0]
    return {"sureklilik_per_style": cont, "sureklilik_median": float(np.median(list(cont.values()))),
            "sureklilik_max": float(max(cont.values())), "gercek_duzey_esigi": real,
            "gercek_duzeyde_rulo": int(sum(v >= real for v in cont.values()))}


def untrained_check(cfg, styles, stats, ema, device, log, out):
    compose_check_rolls(cfg, styles, stats, ema, device, out)
    summary = continuity(styles, out)
    with open(os.path.join(out, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"egit: untrained composer (step 0): continuity median {summary['sureklilik_median']:.3f}, highest "
        f"{summary['sureklilik_max']:.3f} (each check needs a median above this)")
    return summary


def short_gate(cfg, styles, stats, ema, device, log, out):
    """§3: the whole chain, one clip per style, composer seed = sesleştirici seed = style index. Returns the summary
    (continuity, plus the sound part for the report)."""
    import soundfile as sf
    from audiobox_aesthetics.infer import initialize_predictor
    from zincir import Seslestirici
    rolls = compose_check_rolls(cfg, styles, stats, ema, device, out)
    ses = Seslestirici(device)
    batch, noise_batch, bad, roll_means = [], [], 0, {}
    for i, style in enumerate(styles):
        roll = rolls[style]
        roll_means[style] = float(roll.mean())
        cut = ses.render(style, roll, i)
        if not np.isfinite(cut).all() or np.abs(cut).max() < 1e-3:
            bad += 1
            cut = np.nan_to_num(cut)
        sf.write(os.path.join(out, f"{style}.wav"), np.clip(cut, -1, 1), VAE_RATE, subtype="PCM_16")
        batch.append({"path": torch.from_numpy(np.clip(cut, -1, 1)[None].copy()).float(), "sample_rate": VAE_RATE})
        noise = ses.noise_cut(i)
        noise_batch.append({"path": torch.from_numpy(np.clip(noise, -1, 1)[None].copy()).float(),
                            "sample_rate": VAE_RATE})
    del ses
    torch.cuda.empty_cache()
    predictor = initialize_predictor()
    pq = [row["PQ"] for row in predictor.forward(batch)]
    noise_pq = [row["PQ"] for row in predictor.forward(noise_batch)]
    need = max(cfg["train"]["gate_min_pq"], float(np.mean(noise_pq)) + cfg["train"]["gate_noise_margin"])
    summary = {"silent_or_nan": bad, "PQ": float(np.mean(pq)), "PQ_noise_baseline": float(np.mean(noise_pq)),
               "PQ_needed": need, "PQ_per_style": dict(zip(styles, pq)), "roll_mean_per_style": roll_means}
    summary.update(continuity(styles, out))
    summary["sound_pass"] = bad <= len(styles) // 2 and summary["PQ"] >= need
    del predictor
    torch.cuda.empty_cache()
    return summary


def speed_test(cfg, styles, device, log, path):
    model = RollDiT(cfg["model"], len(styles), cfg["data"]["window_frames"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    b, frames = cfg["data"]["batch_size"], cfg["data"]["window_frames"]
    x = torch.randn(b, frames, cfg["model"]["keys"], device=device)
    style = torch.randint(0, len(styles), (b,), device=device)
    for i in range(30):
        if i == 10:
            torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            flow = losses(model, x, style)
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
    p.add_argument("--cikti", default=EXP2)
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP2, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    styles, device = cfg["styles"], torch.device("cuda")
    tcfg, dcfg = cfg["train"], cfg["data"]
    out = args.cikti
    ckpt_dir, curves = (os.path.join(out, x) for x in ("checkpoints", "egriler"))
    speed_path = os.path.join(out, "hiz_testi.json")
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if args.hiz_testi:
        speed_test(cfg, styles, device, log, speed_path)
        return

    train_rows = [r for r in load_split(dcfg["manifest"], "train") if not r.get("exclude_reason")]
    val_rows = [r for r in load_split(dcfg["manifest"], "validation") if not r.get("exclude_reason")]
    if not os.path.exists(dcfg["stats"]):
        roll_stats(train_rows, dcfg["roll_dir"], dcfg["stats"], log)
    with open(dcfg["stats"], encoding="utf-8") as f:
        stats = json.load(f)
    if args.kod_testi:
        max_steps = args.kod_testi
        tcfg = dict(tcfg, val_every=max(2, args.kod_testi // 2), warmup_steps=2, collapse_after=0, check_hours=[1e9])
        if os.environ.get("ASAMA2_TEST_GATE"):  # code test of the check only: at the first validation
            tcfg["check_hours"] = [0.0]
        val_rows = val_rows[:16]
    else:
        with open(speed_path, encoding="utf-8") as f:
            max_steps = json.load(f)["max_steps"]
    weights = track_weights(train_rows, dcfg["style_balance_power"], dcfg["artist_balance_power"])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows) * 50, replacement=True)
    train_loader = DataLoader(Windows(train_rows, cfg, "train", styles, stats, True), dcfg["batch_size"],
                              sampler=sampler, num_workers=dcfg["workers"], pin_memory=True, drop_last=True,
                              persistent_workers=dcfg["workers"] > 0)
    val_loader = DataLoader(Windows(val_rows, cfg, "validation", styles, stats, False), dcfg["batch_size"],
                            num_workers=0)

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(curves, exist_ok=True)
    model = RollDiT(cfg["model"], len(styles), dcfg["window_frames"]).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], betas=tuple(tcfg["betas"]),
                            weight_decay=tcfg["weight_decay"])
    st = {"step": 0, "best": math.inf, "stale": 0, "train_seconds": 0.0, "lr_scale": 1.0, "rollbacks": 0,
          "loss_floor": math.inf, "untrained_max": None, "checks": 0}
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
        log(f"egit: resumed at step {st['step']}, best {st['best']:.5f}, lr scale {st['lr_scale']}, checks done "
            f"{st['checks']}/{len(tcfg['check_hours'])}")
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
        st["untrained_max"] = untrained_check(cfg, styles, stats, ema, device, log,
                                              os.path.join(out, "kisa_kapi_0"))["sureklilik_max"]
        save(last)

    def check_due():
        return st["checks"] < len(tcfg["check_hours"]) and st["train_seconds"] >= tcfg["check_hours"][st["checks"]] * 3600

    def run_check():
        """§3: "is it learning?" = median continuity of best.pt's 10 rolls > highest untrained value. Fail -> stop."""
        hours = tcfg["check_hours"][st["checks"]]
        folder = os.path.join(out, f"kontrol_{hours:g}s")
        best = RollDiT(cfg["model"], len(styles), dcfg["window_frames"]).to(device)
        best.load_state_dict(torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=device,
                                        weights_only=False)["ema"])
        g = short_gate(cfg, styles, stats, best, device, log, folder)
        del best
        torch.cuda.empty_cache()
        g["passes"] = g["sureklilik_median"] > st["untrained_max"]
        with open(os.path.join(folder, "sonuc.json"), "w", encoding="utf-8") as f:
            json.dump(g, f, indent=2)
        st["checks"] += 1
        log(f"egit: check {st['checks']}/{len(tcfg['check_hours'])} 'is it learning?' ({hours:g} h) at step {st['step']} "
            f"({st['train_seconds'] / 3600:.2f} h): continuity median {g['sureklilik_median']:.3f} (needs > untrained "
            f"max {st['untrained_max']:.3f}) -> {'PASS' if g['passes'] else 'FAIL'}; reported only: real-level rolls "
            f"{g['gercek_duzeyde_rulo']}/10, chain silent/NaN {g['silent_or_nan']}/10, PQ {g['PQ']:.3f} (noise "
            f"{g['PQ_noise_baseline']:.3f})")
        if not g["passes"]:
            save(last)
            log("egit: decision 'ogrenme yok', training stopped (§3)")
            raise SystemExit(3)

    model.train()
    meter, tick, raised = [], time.time(), 0
    while st["step"] < max_steps and st["stale"] < tcfg["patience"]:
        rolled_back = False
        for x, style in train_loader:
            x = x.to(device, non_blocking=True)
            style = style.to(device, non_blocking=True)
            style = torch.where(torch.rand(len(style), device=device) < dcfg["null_style_prob"],
                                torch.full_like(style, len(styles)), style)
            for group in opt.param_groups:
                group["lr"] = lr_at(st["step"], tcfg, max_steps) * st["lr_scale"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flow = losses(model, x, style)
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
                watch_dir = os.path.join(out, "izleme_rulolar")
                compose_check_rolls(cfg, styles, stats, ema, device, watch_dir)
                c = continuity(styles, watch_dir)
                append_csv(os.path.join(curves, "sureklilik.csv"),
                           {"step": st["step"], "train_hours": round(st["train_seconds"] / 3600, 4),
                            "median": round(c["sureklilik_median"], 4),
                            "min": round(min(c["sureklilik_per_style"].values()), 4),
                            "max": round(c["sureklilik_max"], 4), "real_level_rolls": c["gercek_duzeyde_rulo"]})
                log(f"egit: step {st['step']}/{max_steps} val_flow {vflow:.5f} best {st['best']:.5f} {status} "
                    f"({st['train_seconds'] / 3600:.2f} h); continuity median {c['sureklilik_median']:.3f} "
                    f"(monitoring only)")
                if check_due():
                    run_check()
                if raised == 0:
                    save(last)
                tick = time.time()
                model.train()
            if st["step"] >= max_steps or st["stale"] >= tcfg["patience"]:
                break
        if rolled_back:
            continue
    while st["checks"] < len(tcfg["check_hours"]):
        log("egit: training ended before a pending check -> it runs now on best.pt (§3)")
        run_check()
    log(f"egit: done at step {st['step']}, best val_flow {st['best']:.5f}, rollbacks {st['rollbacks']}, "
        f"{'early stop' if st['stale'] >= tcfg['patience'] else 'max_steps reached'}")


if __name__ == "__main__":
    main()
