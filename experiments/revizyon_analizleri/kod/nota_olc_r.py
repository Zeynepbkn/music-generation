"""Per-clip note scores (A3, A4) and melody measures (A1, A2) -> olcumler/takip.csv, melodi.csv. Six processes.
    python -X utf8 experiments/revizyon_analizleri/kod/nota_olc_r.py"""
import csv
import glob
import json
import os
import zlib
from multiprocessing import Pool

import numpy as np
from olculer import MEASURES, follow, melody
from ortak_r import ANA, CONDITIONS_A3, OLCUM, ROOT, SYSTEMS, TRANS, measure_jobs, runs, target_roll

os.chdir(ROOT)
JOBS = {j["name"]: j for j in measure_jobs()}
NAMES = sorted(JOBS)
BY = {}
for n_ in NAMES:
    BY.setdefault(JOBS[n_]["style"], []).append(n_)


def out_roll(s, sysm, name):
    return np.load(f"{TRANS}/{s}/{sysm}/{name}.npy").astype(np.float32) / 255


def one(name):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    fol, mel = [], []
    base = {"clip": name, "style": JOBS[name]["style"], "artist": ARTIST[name]}
    for s in ("gercek", "vae_tavan", "seslestirici", "zincir"):
        fol.append({"system": s, "against": "input", **base, **follow(out_roll("olcum", s, name), target_roll(s, name))})
    peers = BY[JOBS[name]["style"]]
    other = peers[(peers.index(name) + 1) % len(peers)]
    fol.append({"system": "seslestirici", "against": "other_track", **base,
                **follow(out_roll("olcum", "seslestirici", name), target_roll("gercek", other))})
    for c in CONDITIONS_A3:
        if os.path.exists(f"{TRANS}/bozuk/{c}/{name}.npy"):
            g = out_roll("bozuk", c, name)
            fol.append({"system": c, "against": "input", **base, **follow(g, target_roll(c, name))})
            fol.append({"system": c, "against": "original", **base, **follow(g, target_roll("gercek", name))})
    real = runs(target_roll("gercek", name))
    keys = rng.permutation([k for _, _, k in real])
    starts = [int(rng.integers(0, 500 - (b - a) + 1)) for a, b, _ in real]
    sets = {"roll/real": real, "roll/composed": runs(target_roll("zincir", name)),
            "roll/real_pitch_shuffled": sorted((a, b, int(k)) for (a, b, _), k in zip(real, keys)),
            "roll/real_time_shuffled": sorted((s, s + b - a, k) for (a, b, k), s in zip(real, starts))}
    for s in SYSTEMS:
        sets[f"audio/{s}"] = runs(out_roll("olcum", s, name))
    for s, ev in sets.items():
        mel.append({"source": s, **base, **melody(ev, rng)})
    return fol, mel


ARTIST = {}
from ortak_r import test_rows  # noqa: E402
for r_ in test_rows():
    ARTIST[r_["track_id"]] = r_["artist"]

if __name__ == "__main__":
    with Pool(6) as p:
        res = p.map(one, NAMES, chunksize=8)
    fol, mel = [x for r in res for x in r[0]], [x for r in res for x in r[1]]
    key = json.load(open(f"{ANA}/dinleme/cevap_anahtari.json", encoding="utf-8"))
    rate = {r["id"]: r for p in glob.glob(f"{ANA}/dinleme/puanlar_zeynep_oturum*.csv")
            for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
    lis = [{"source": k["condition"], "clip": k["group"], "style": k["style"], "melody": rate[i]["melodi"],
            "quality": rate[i]["kalite"], **melody(runs(out_roll("dinleme", k["condition"], k["group"])),
                                                   np.random.default_rng(zlib.crc32(i.encode())))} for i, k in key.items()]
    for n, rows in (("takip", fol), ("melodi", mel), ("melodi_dinleme", lis)):
        with open(f"{OLCUM}/{n}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(n, len(rows))
