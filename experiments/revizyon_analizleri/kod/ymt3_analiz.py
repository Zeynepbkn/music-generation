"""A5 statistics: YourMT3+ transcription of an output against the YourMT3+ transcription of the original recording.
    python -X utf8 experiments/revizyon_analizleri/kod/ymt3_analiz.py"""
import json
import os

import mir_eval
import numpy as np
import pandas as pd
from ortak_r import OLCUM, OUT, a3_jobs, test_rows

art = {r["track_id"]: r["artist"] for r in test_rows()}
J = a3_jobs()
rng = np.random.default_rng(0)


def load(s, n):
    return json.load(open(f"{OUT}/ymt3/{s}/{n}.json"))


def prf(est, ref):
    if not est or not ref:
        return [np.nan] * 3
    iv = lambda e: np.array([[a, max(b, a + .01)] for a, b, _ in e])  # noqa: E731
    hz = lambda e: 440. * 2 ** ((np.array([m for *_, m in e]) - 69) / 12)  # noqa: E731
    return mir_eval.transcription.precision_recall_f1_overlap(iv(ref), hz(ref), iv(est), hz(est), onset_tolerance=.05, offset_ratio=None)[:3]


rows = []
for i, j in enumerate(J):
    n, other = j["name"], J[i // 10 * 10 + (i + 1) % 10]["name"]
    if not all(os.path.exists(f"{OUT}/ymt3/{s}/{x}.json") for s in ("gercek", "vae_tavan", "seslestirici") for x in (n, other)):
        continue
    ref = load("gercek", n)
    for s in ("vae_tavan", "seslestirici"):
        rows.append([s, n, art[n], len(load(s, n)), len(ref), *prf(load(s, n), ref)])
    rows.append(["other_track", n, art[n], 0, len(ref), *prf(load("seslestirici", n), load("gercek", other))])
D = pd.DataFrame(rows, columns=["system", "clip", "artist", "notes", "notes_ref", "note_p", "note_r", "note_f"])
D.to_csv(f"{OLCUM}/ymt3.csv", index=False)


def clus(d, a, lv=95):
    d = pd.Series(np.asarray(d, float))
    ok = d.notna().values
    g = d[ok].groupby(np.asarray(a)[ok]).agg(["sum", "count"]).values
    i = rng.integers(0, len(g), (4000, len(g)))
    b = g[i, 0].sum(1) / g[i, 1].sum(1)
    s = rng.integers(0, 2, (10000, len(g))) * 2 - 1
    return {"mean": round(float(g[:, 0].sum() / g[:, 1].sum()), 4), "n": int(ok.sum()),
            "ci": [round(float(x), 4) for x in np.percentile(b, [(100 - lv) / 2, 50 + lv / 2])],
            "p": round(float((np.sum(abs(s @ g[:, 0]) >= abs(g[:, 0].sum()) - 1e-12) + 1) / 10001), 5)}


W = {s: g.set_index("clip") for s, g in D.groupby("system")}
res = {s: {c: clus(g[c], g.artist) for c in ("note_p", "note_r", "note_f")} for s, g in W.items()}
a, b = W["seslestirici"], W["vae_tavan"]
res["synth_minus_vae"] = {c: {**clus(a[c] - b[c], a.artist), "ci90": clus(a[c] - b[c], a.artist, 90)["ci"]} for c in ("note_p", "note_r", "note_f")}
T = pd.read_csv(f"{OLCUM}/takip.csv")
T = T[T.against == "input"].set_index(["system", "clip"])
bp = {s: [float(T.loc[(s, c), "note_f"]) for c in W[s].index] for s in ("vae_tavan", "seslestirici")}
res["basic_pitch_same_tracks"] = {s: round(float(np.mean(v)), 4) for s, v in bp.items()}
res["r_between_transcribers"] = {s: round(float(pd.Series(v).corr(pd.Series(W[s].note_f.values))), 3) for s, v in bp.items()}
json.dump(res, open(f"{OLCUM}/ymt3.json", "w"), indent=1)
print(json.dumps(res, indent=1))
