"""A10: dataset by style, source, artist and duration, and objective per-clip measures with artist-clustered CIs.
    python -X utf8 experiments/revizyon_analizleri/kod/veri_ozet.py"""
import json
import os

import numpy as np
import pandas as pd
from ortak_r import ANA, OLCUM, ROOT

os.chdir(ROOT)
t = pd.read_csv("data/manifests/tracks.csv", encoding="utf-8-sig")
t = t[t.split.isin(["train", "validation", "test"]) & t.exclude_reason.isna()].copy()
t["src"] = np.where(t.source.str.contains("jamendo"), "MTG-Jamendo", np.where(t.source == "fma_full", "FMA", "Collected"))
o = {"style": {}, "source": {}, "split": {}}
for s, g in t.groupby("split"):
    c = g.artist.value_counts()
    o["split"][s] = {"tracks": len(g), "hours": round(g.duration.sum() / 3600, 1), "artists": int(g.artist.nunique()),
                     "duration_s": [round(x) for x in g.duration.quantile([0.05, .25, .5, .75, 0.95])], "min_max": [g.duration.min(), g.duration.max()],
                     "tracks_per_artist_median": float(c.median()), "max": int(c.max()), "share_top10_artists": round(c.head(10).sum() / len(g), 3)}
    o["source"][s] = {k: [len(x), round(x.duration.sum() / 3600, 1), int(x.artist.nunique())] for k, x in g.groupby("src")}
    o["style"][s] = {k: [len(x), round(x.duration.sum() / 3600, 1), int(x.artist.nunique()), round(x.duration.median())] for k, x in g.groupby("style")}
o["license_unknown_or_unverified"] = int(t.license.str.contains("unknown|unverified").sum())
ov = {a: b for a, b in t.groupby("artist").split.nunique().items() if b > 1}
o["artists_in_two_splits"] = len(ov)
json.dump(o, open(f"{OLCUM}/veri.json", "w"), indent=1)
print(json.dumps(o))
from scipy.stats import rankdata  # noqa: E402,F401
rng = np.random.default_rng(0)
c = pd.read_csv(f"{ANA}/olcumler/kesit_olcumleri.csv")
art = t.set_index("track_id").artist
c["track"] = c["clip"].str[:-4]
P = {m: c.pivot(index="track", columns="system", values=m) for m in ("PQ", "CE", "CU", "kl_passt", "over_E1")}
A = art[P["PQ"].index].values
r = {}
for m, x in P.items():
    r[m] = {}
    for a, b in (("seslestirici", "v2b"), ("zincir", "v2b"), ("zincir", "seslestirici"), ("v2b", "sifirdan"), ("seslestirici", "gercek"), ("v2b", "v2"), ("v2b", "gercek")):
        g = (x[a] - x[b]).groupby(A).agg(["sum", "count"]).values
        i = rng.integers(0, len(g), (4000, len(g)))
        bs = g[i, 0].sum(1) / g[i, 1].sum(1)
        s = rng.integers(0, 2, (10000, len(g))) * 2 - 1
        p = (np.sum(abs(s @ g[:, 0]) >= abs(g[:, 0].sum()) - 1e-12) + 1) / 10001
        r[m][f"{a}-{b}"] = [round(float(g[:, 0].sum() / g[:, 1].sum()), 4), [round(float(q), 4) for q in np.percentile(bs, [2.5, 97.5])], round(float(p), 5)]
json.dump(r, open(f"{OLCUM}/kesit_olcu_farklari.json", "w"), indent=1)
for m in r:
    print(m, r[m])
