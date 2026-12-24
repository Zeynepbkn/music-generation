"""Statistics over takip.csv, melodi.csv, melodi_dinleme.csv (A1-A5). Tracks of one artist are not independent: every CI is
a bootstrap over the 100 test artists (4,000 resamples) and every p value a sign-flip test on the artist sums.
    python -X utf8 experiments/revizyon_analizleri/kod/nota_istatistik.py"""
import json
import os

import numpy as np
import pandas as pd
from olculer import MEASURES
from ortak_r import CONDITIONS_A3, OLCUM, ROOT
from scipy.stats import rankdata, spearmanr

os.chdir(ROOT)
rng = np.random.default_rng(0)
F, M, L = (pd.read_csv(f"{OLCUM}/{n}.csv") for n in ("takip", "melodi", "melodi_dinleme"))
SC = ["note_p", "note_r", "note_f", "frame_p", "frame_r", "frame_f"]


def clus(d, art, n=4000, level=95):
    """mean, CI and sign-flip p of per-track values d, clustered by artist"""
    d = pd.Series(np.asarray(d, float))
    ok = d.notna().values
    g = d[ok].groupby(np.asarray(art)[ok]).agg(["sum", "count"]).values
    m = g[:, 0].sum() / g[:, 1].sum()
    i = rng.integers(0, len(g), (n, len(g)))
    b = g[i, 0].sum(1) / g[i, 1].sum(1)
    s = rng.integers(0, 2, (n, len(g))) * 2 - 1
    p = (np.sum(abs(s @ g[:, 0]) >= abs(g[:, 0].sum()) - 1e-12) + 1) / (n + 1)
    a = (100 - level) / 2
    return {"mean": float(m), "ci": np.percentile(b, [a, 100 - a]).tolist(), "p": float(p)}


def holm(ps):
    o, run, out = np.argsort(ps), 0, np.empty(len(ps))
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


res = {"follow": {}, "follow_diff": {}, "a3": {}, "melody": {}, "composed_minus_real": {}, "rating": {}}
W = {(s, a): g.set_index("clip").sort_index() for (s, a), g in F.groupby(["system", "against"])}
for k, g in W.items():
    res["follow"]["/".join(k)] = {c: clus(g[c], g.artist) for c in SC}
for a, b in (("seslestirici", "vae_tavan"), ("zincir", "seslestirici")):
    x, y = W[a, "input"], W[b, "input"]
    res["follow_diff"][f"{a}-{b}"] = {c: {**clus(x[c] - y[c], x.artist), "ci90": clus(x[c] - y[c], x.artist, level=90)["ci"],
                                         "r_across_tracks": float(np.corrcoef(x[c], y[c])[0, 1])} for c in SC}
base = W["seslestirici", "input"]
pq = json.load(open(f"{OLCUM}/a3_audiobox.json")) if os.path.exists(f"{OLCUM}/a3_audiobox.json") else {}
P0 = pd.read_csv("experiments/acik_ortuk_karsilastirma/olcumler/kesit_olcumleri.csv")
P0 = P0[P0.system == "seslestirici"].set_index(P0[P0.system == "seslestirici"]["clip"].str[:-4])
for c in CONDITIONS_A3:
    if (c, "input") not in W:
        continue
    x = W[c, "input"]
    b = base.loc[x.index]
    r = {"n": len(x), "input": {k: clus(x[k], x.artist) for k in SC}, "d_input": {k: clus(x[k] - b[k], x.artist) for k in SC},
         "original_note_f": clus(W[c, "original"].note_f, x.artist)}
    r["baseline"] = {k: float(b[k].mean()) for k in SC}
    if pq:
        q = pd.Series({n: pq[f"{c}/{n}"]["PQ"] for n in x.index})
        r["PQ"], r["PQ_base"], r["d_PQ"] = float(q.mean()), float(P0.PQ[x.index].mean()), clus(q - P0.PQ[x.index], x.artist)
    res["a3"][c] = r

T = {s: g.set_index("clip").sort_index() for s, g in M.groupby("source")}
for s, g in T.items():
    res["melody"][s] = {m: clus(g[m], g.artist) for m in MEASURES}


def cliff(a, b):
    a, b = np.asarray(a.dropna()), np.asarray(b.dropna())
    r = rankdata(np.r_[a, b])[:len(a)].sum()
    return float(2 * (r - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)) - 1)


def compare(a, b):
    out = {}
    for m in MEASURES:
        d = T[a][m] - T[b][m]
        out[m] = {**clus(d, T[a].artist), "cliff": cliff(T[a][m], T[b][m]), "real_sd": float(T[b][m].std())}
    for m, p in zip(MEASURES, holm([out[m]["p"] for m in MEASURES])):
        out[m]["p_holm"] = float(p)
    return out


R = "roll/real"
res["composed_minus_real"] = compare("roll/composed", R)
res["pitch_shuffled_minus_real"] = compare("roll/real_pitch_shuffled", R)
res["time_shuffled_minus_real"] = compare("roll/real_time_shuffled", R)
for s in ("vae_tavan", "seslestirici", "zincir", "v2b", "sifirdan"):
    res[f"audio_{s}_minus_real"] = compare(f"audio/{s}", "audio/gercek")

res["audio_zincir_minus_v2b"] = compare("audio/zincir", "audio/v2b")
res["audio_zincir_minus_seslestirici"] = compare("audio/zincir", "audio/seslestirici")

# two-sample classifier: can real and composed rolls be told apart from the measures? 5 folds grouped by track
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold, cross_val_predict  # noqa: E402


def auc(a, b):
    X = pd.concat([a[list(MEASURES)], b[list(MEASURES)]]).fillna(-1).values
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    g = np.r_[a.artist.values, b.artist.values]
    pr = cross_val_predict(RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=4), X, y, groups=g,
                           cv=GroupKFold(5), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, pr))


res["classifier_auc"] = {"composed_vs_real": auc(T[R], T["roll/composed"]),
                         "pitch_shuffled_vs_real": auc(T[R], T["roll/real_pitch_shuffled"]),
                         "time_shuffled_vs_real": auc(T[R], T["roll/real_time_shuffled"])}

# A2: agreement with the listener on the 150 rated clips
L["group"] = L["clip"]
gen = L[L.source != "gercek"]


def within(df, by, m, y):
    """Spearman correlation of m and y after ranking inside each level of `by`, bootstrap over groups g01-g30"""
    d = df[["group", by, m, y]].dropna().copy() if by != "group" else df[["group", m, y]].dropna().copy()
    d["a"] = d.groupby(by)[m].transform(lambda v: rankdata(v) - (len(v) + 1) / 2)
    d["b"] = d.groupby(by)[y].transform(lambda v: rankdata(v) - (len(v) + 1) / 2)
    q = d.groupby("group").apply(lambda v: pd.Series([(v.a * v.b).sum(), (v.a ** 2).sum(), (v.b ** 2).sum()]), include_groups=False).values
    r = q.sum(0)
    i = rng.integers(0, len(q), (4000, len(q)))
    s = q[i].sum(1)
    b = s[:, 0] / np.sqrt(s[:, 1] * s[:, 2])
    return {"rho": float(r[0] / np.sqrt(r[1] * r[2])), "ci": np.percentile(b, [2.5, 97.5]).tolist()}


for m in MEASURES:
    res["rating"][m] = {"within_group_generated": within(gen, "group", m, "melody"),
                        "within_system_generated": within(gen, "source", m, "melody"),
                        "within_group_quality": within(gen, "group", m, "quality")}
json.dump(res, open(f"{OLCUM}/nota_istatistik.json", "w"), indent=1)

f3 = lambda d: f"{d['mean']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"  # noqa: E731
for k, v in res["follow"].items():
    print(k, {c: f3(v[c]) for c in SC})
for k, v in res["follow_diff"].items():
    print(k, {c: (f3(v[c]), "90", np.round(v[c]["ci90"], 4).tolist(), "p", round(v[c]["p"], 4), "r", round(v[c]["r_across_tracks"], 2)) for c in SC})
for k, v in res["a3"].items():
    print("A3", k, v["n"], "noteF", f3(v["input"]["note_f"]), "d", f3(v["d_input"]["note_f"]), "P/R", round(v["input"]["note_p"]["mean"], 3), round(v["input"]["note_r"]["mean"], 3),
          "frame d", f3(v["d_input"]["frame_f"]), "PQ", v.get("PQ"), v.get("PQ_base"), f3(v["d_PQ"]) if "d_PQ" in v else "")
print("\nmeasure | " + " | ".join(T))
for m in MEASURES:
    print(m, "|", " | ".join(f"{res['melody'][s][m]['mean']:.3f}" for s in T))
for n in ("composed_minus_real", "pitch_shuffled_minus_real", "time_shuffled_minus_real", "audio_seslestirici_minus_real", "audio_zincir_minus_real", "audio_v2b_minus_real", "audio_sifirdan_minus_real", "audio_zincir_minus_v2b", "audio_zincir_minus_seslestirici"):
    print("\n" + n)
    for m in MEASURES:
        v = res[n][m]
        print(f"  {m:20s} {f3(v)} cliff {v['cliff']:+.2f} pH {v['p_holm']:.4f}")
print(res["classifier_auc"])
for m, v in res["rating"].items():
    print(f"{m:20s}", *(f"{k}: {x['rho']:+.2f} [{x['ci'][0]:+.2f},{x['ci'][1]:+.2f}]" for k, x in v.items()))
