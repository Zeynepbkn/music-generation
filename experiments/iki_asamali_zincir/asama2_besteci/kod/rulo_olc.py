"""asama2_besteci §6 (reported only): measures of the composer's note rolls against real rolls, on the kept 20 s
(frames 125-625 of the 30 s window).

Sources: referans = the middle-window rolls of the 180 asama1 referans validation tracks; gercek = the rolls of the 99
measurement tracks; besteci = rulolar/olcum/<name>.npy (99). Per roll (values in [0, 1], 'active' = > 0.3, Basic Pitch's
frame threshold): ortalama (mean value), aktif_kare (share of frames with an active key), cok_seslilik (active keys per
frame), baslangic_hizi (rising edges of active keys per second), ortalama_perde (mean MIDI of active cells),
perde_entropisi and ton_netligi (pitch-class histogram of the active cells weighted by value, Krumhansl-Kessler key
profiles, as melodi_olc.measures).
Memorisation (E1_rulo): 12-bin chroma at 5 frames/s (mean of 5 frames), a 20 s roll = 100 x 12, z-normalised; highest
Pearson r to every 20 s train window at a 5 s stride. Threshold = 99th percentile of the real validation rolls
(referans + gercek); reported as the count above it.
Writes olcumler/{rulo.json, rulo_kesitler.csv}. Project environment:
    python -X utf8 experiments/iki_asamali_zincir/asama2_besteci/kod/rulo_olc.py"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak2 import (A1_MEASURE_CLIPS, CUT, LATENT_FPS, MEASURES2, ROLLS, ROLLS2, ROOT, WINDOW, Log,  # noqa: E402
                    measure_tracks, validation_rows, window_start)

KEYS_LOW = 21
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
FIRST, LAST = int(CUT[0] * LATENT_FPS), int(CUT[1] * LATENT_FPS)
POOL, STRIDE = 5, 25  # 25 -> 5 frames/s; train windows every 5 s (25 roll frames)


def sureklilik(roll):
    """Lag-1 autocorrelation of the roll over time (all keys pooled, per-key mean removed): ~0 for frame-wise noise,
    0.85-0.98 for the real validation rolls."""
    x = roll - roll.mean(0)
    return float((x[1:] * x[:-1]).sum() / ((x * x).sum() + 1e-9))


def val_sureklilik():
    """sureklilik of the kept 20 s of every validation track's middle window."""
    return np.array([sureklilik(track_roll(r["track_id"])) for r in validation_rows()])


def stats(roll):
    active = roll > 0.3
    weight = roll * active
    pc = np.zeros(12)
    for k in range(88):
        pc[(KEYS_LOW + k) % 12] += weight[:, k].sum()
    if pc.sum() > 0:
        h = pc / pc.sum()
        entropy = float(-(h[h > 0] * np.log2(h[h > 0])).sum())
        clarity = float(max(np.corrcoef(np.roll(prof, s), pc)[0, 1] for prof in (MAJOR, MINOR) for s in range(12)))
        pitch = float((weight * (KEYS_LOW + np.arange(88))[None]).sum() / weight.sum())
    else:
        entropy, clarity, pitch = 0.0, 0.0, 0.0
    rises = (active[1:] & ~active[:-1]).sum()
    runs = []
    for k in range(88):
        e = np.flatnonzero(np.diff(np.r_[0, active[:, k].astype(np.int8), 0]))
        runs += list(e[1::2] - e[::2])
    return {"sureklilik": sureklilik(roll), "nota_suresi_s": float(np.mean(runs) / LATENT_FPS) if runs else 0.0,
            "ortalama": float(roll.mean()), "aktif_kare": float(active.any(1).mean()),
            "cok_seslilik": float(active.sum(1).mean()), "baslangic_hizi": float(rises / (len(roll) / LATENT_FPS)),
            "ortalama_perde": pitch, "perde_entropisi": entropy, "ton_netligi": clarity}


def chroma5(roll):
    """(frames, 88) -> (frames // 5, 12)."""
    n = len(roll) // POOL * POOL
    c = np.zeros((n, 12), np.float32)
    for k in range(88):
        c[:, (KEYS_LOW + k) % 12] += roll[:n, k]
    return c.reshape(-1, POOL, 12).mean(1)


def znorm(v):
    v = v.ravel().astype(np.float32)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def track_roll(track):
    start = window_start(track)
    r = np.load(os.path.join(ROLLS, "validation", f"{track}.npy"), mmap_mode="r")[start:start + WINDOW]
    return np.asarray(r, np.float32)[FIRST:LAST] / 255.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rulolar", default=os.path.join(ROLLS2, "olcum"), help="code test only: another roll folder")
    p.add_argument("--cikti", default=MEASURES2, help="code test only: another output folder")
    p.add_argument("--limit-train", type=int, help="code test only: first N train tracks for E1_rulo")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    sys.path.insert(0, ROOT)
    from src.data.mel_dataset import load_split
    import yaml
    with open(os.path.join(os.path.dirname(MEASURES2), "config.yaml"), encoding="utf-8") as f:
        styles = yaml.safe_load(f)["styles"]
    items = measure_tracks(styles)
    ref_ids = {os.path.basename(f)[:-4] for f in os.listdir(os.path.join(A1_MEASURE_CLIPS, "referans"))}
    sources = {"referans": [(r["track_id"], track_roll(r["track_id"])) for r in validation_rows()
                            if r["track_id"] in ref_ids],
               "gercek": [(m["name"], track_roll(m["track_id"])) for m in items]}
    names = [m["name"] for m in items if os.path.exists(os.path.join(args.rulolar, f"{m['name']}.npy"))]
    sources["besteci"] = [(n, np.load(os.path.join(args.rulolar, f"{n}.npy")).astype(np.float32)[FIRST:LAST] / 255.0)
                          for n in names]
    if not sources["besteci"]:
        raise SystemExit("rulo_olc: no composer rolls")

    train = [r for r in load_split(os.path.join("data", "manifests", "tracks.csv"), "train")
             if not r.get("exclude_reason")][:args.limit_train]
    span = (LAST - FIRST) // POOL  # 100 chroma frames = 20 s
    bank = []
    for r in train:
        c = chroma5(np.load(os.path.join(ROLLS, "train", f"{r['track_id']}.npy")).astype(np.float32) / 255.0)
        for s in range(0, len(c) - span + 1, STRIDE // POOL):
            bank.append(znorm(c[s:s + span]))
    bank = np.stack(bank).astype(np.float32)
    log(f"rulo_olc: E1_rulo bank {len(bank)} train windows from {len(train)} tracks")

    rows, result = [], {"systems": {}, "E1_rulo_windows": len(bank)}
    best = {}
    for system, items_ in sources.items():
        q = np.stack([znorm(chroma5(r)) for _, r in items_]).astype(np.float32)
        best[system] = np.concatenate([(q[i:i + 64] @ bank.T).max(1)
                                       for i in range(0, len(q), 64)]) / q.shape[1]
        for (name, roll), b in zip(items_, best[system]):
            rows.append({"system": system, "name": name, **stats(roll), "train_max_r": float(b)})
    threshold = float(np.percentile(np.concatenate([best["referans"], best["gercek"]]), 99))
    for system in sources:
        mine = [r for r in rows if r["system"] == system]
        keys = [k for k in mine[0] if k not in ("system", "name")]
        result["systems"][system] = {k: float(np.mean([r[k] for r in mine])) for k in keys}
        result["systems"][system].update(rolls=len(mine), E1_rulo_over=int(sum(r["train_max_r"] > threshold for r in mine)))
        s = result["systems"][system]
        log(f"rulo_olc: {system} ({len(mine)}): sureklilik {s['sureklilik']:.3f}, nota {s['nota_suresi_s']:.2f} s, aktif {s['aktif_kare']:.3f}, cok_ses {s['cok_seslilik']:.2f}, "
            f"baslangic/s {s['baslangic_hizi']:.2f}, perde {s['ortalama_perde']:.1f}, entropi {s['perde_entropisi']:.3f}, "
            f"ton {s['ton_netligi']:.3f}, train max r {s['train_max_r']:.3f}, E1_rulo {s['E1_rulo_over']}/{len(mine)}")
    result["E1_rulo_threshold"] = threshold
    os.makedirs(args.cikti, exist_ok=True)
    with open(os.path.join(args.cikti, "rulo.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.cikti, "rulo_kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
