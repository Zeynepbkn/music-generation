"""LaTeX rows of the table "Differences Between Systems": FAD and KAD from fad_test.py, KL-PaSST and PQ per clip.
    python -X utf8 experiments/revizyon_analizleri/kod/tablo_anlamlilik.py"""
import json
import os

import numpy as np
import pandas as pd
from ortak_r import OLCUM, ROOT, test_rows

os.chdir(ROOT)
art = {r["track_id"]: r["artist"] for r in test_rows()}
P = pd.read_csv("experiments/acik_ortuk_karsilastirma/olcumler/kesit_olcumleri.csv")
P["clip"] = P["clip"].str[:-4]
W = {s: g.set_index("clip").sort_index() for s, g in P.groupby("system")}
PAIRS = [("seslestirici", "v2b", "Synthesizer $-$ aligned model"), ("zincir", "v2b", "Cascade $-$ aligned model"),
         ("seslestirici", "zincir", "Synthesizer $-$ cascade"), ("v2b", "sifirdan", "Aligned model $-$ from scratch")]
rng = np.random.default_rng(0)


def clus(d):
    g = d.groupby([art[c] for c in d.index]).agg(["sum", "count"]).values
    i = rng.integers(0, len(g), (4000, len(g)))
    s = rng.integers(0, 2, (10000, len(g))) * 2 - 1
    p = (np.sum(abs(s @ g[:, 0]) >= abs(g[:, 0].sum()) - 1e-12) + 1) / 10001
    return d.mean(), *np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5]), p


cols = {}
for f, k in (("vggish", 2), ("clap_fad", 3), ("clap_kad", 1)):
    q = json.load(open(f"{OLCUM}/anlamlilik_{f}.json"))["pairs"]
    cols[f] = ([(q[f"{a}-{b}"]["diff"], *q[f"{a}-{b}"]["ci"], q[f"{a}-{b}"]["p_perm"]) for a, b, _ in PAIRS], k)
for m in ("kl_passt", "PQ"):
    cols[m] = ([clus(W[a][m] - W[b][m]) for a, b, _ in PAIRS], 2)
out = [[n] for *_, n in PAIRS]
res = {}
for m, (v, k) in cols.items():
    o, run, h = np.argsort([x[3] for x in v]), 0, [0] * len(v)
    for r, i in enumerate(o):
        run = h[i] = max(run, min(1, (len(v) - r) * v[i][3]))
    for i, (d, lo, hi, p) in enumerate(v):
        star = "$^{*}$" if h[i] < 0.05 else ""
        out[i].append(f"${d:+.{k}f}$ $[{lo:.{k}f}, {hi:.{k}f}]${star}")
        res[f"{PAIRS[i][0]}-{PAIRS[i][1]}/{m}"] = {"diff": float(d), "ci": [float(lo), float(hi)], "p": float(p), "p_holm": float(h[i])}
json.dump(res, open(f"{OLCUM}/anlamlilik_tablo.json", "w"), indent=1)
for k, v in res.items():
    print(k, {a: np.round(b, 4).tolist() for a, b in v.items()})
open(f"{OLCUM}/anlamlilik_tablo.tex", "w").write("\n".join(" & ".join(r) + r" \\" for r in out))
