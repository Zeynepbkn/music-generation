"""A7-A9: robustness of the two pre-registered decisions, spread and effect sizes, test-retest consistency of the
listener on byte-identical clips of two earlier tests, and the sample size of an independent listening test.
Reads only stored ratings. python -X utf8 experiments/revizyon_analizleri/kod/dinleme_analiz.py"""
import csv
import glob
import hashlib
import json
import os

import numpy as np
from ortak_r import ANA, OLCUM, ROOT
from scipy.stats import binomtest, spearmanr, wilcoxon

os.chdir(ROOT)
rng = np.random.default_rng(0)
key = json.load(open(f"{ANA}/dinleme/cevap_anahtari.json", encoding="utf-8"))
rate = {r["id"]: r for p in glob.glob(f"{ANA}/dinleme/puanlar_zeynep_oturum*.csv")
        for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
C = ("gercek", "seslestirici", "v2b", "zincir", "sifirdan")
G = sorted({k["group"] for k in key.values()})
M = {(k["condition"], k["group"], q): int(rate[i][q]) for i, k in key.items() for q in ("melodi", "kalite")}
style = {k["group"]: k["style"] for k in key.values()}
sess = {k["group"]: k["session"] for k in key.values()}
X = {(c, q): np.array([M[c, g, q] for g in G], float) for c in C for q in ("melodi", "kalite")}
with open(f"{OLCUM}/dinleme_ham_puanlar.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["group", "session", "style", "system", "melody", "audio_quality"])
    EN = {"gercek": "real", "seslestirici": "synthesizer_transcribed_notes", "v2b": "aligned_model", "zincir": "cascade",
          "sifirdan": "from_scratch"}
    w.writerows([g, sess[g], style[g], EN[c], M[c, g, "melodi"], M[c, g, "kalite"]] for g in G for c in C)


def ci(d, fn=np.mean, n=10000):
    b = np.array([fn(d[rng.integers(0, len(d), len(d))]) for _ in range(n)])
    return [round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])]


def rank_biserial(d):
    d = d[d != 0]
    from scipy.stats import rankdata
    r = rankdata(abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def perm(d, n=20000):
    s = rng.integers(0, 2, (n, len(d))) * 2 - 1
    return float((np.sum(abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (n + 1))


def full(d):
    st = np.array([style[g] for g in G])
    se = np.array([sess[g] for g in G])
    by_style = np.array([d[st == s].mean() for s in sorted(set(st))])
    return {"n": len(d), "mean": round(d.mean(), 3), "sd": round(d.std(ddof=1), 3), "median": float(np.median(d)),
            "ci": ci(d), "ci_style_cluster": ci(by_style), "dz": round(d.mean() / d.std(ddof=1), 3),
            "rank_biserial": round(rank_biserial(d), 3), "rb_ci": ci(d, rank_biserial, 2000),
            "p_wilcoxon": float(wilcoxon(d).pvalue), "wilcoxon_method": "asymptotic (ties/zeros)" ,
            "p_wilcoxon_pratt": float(wilcoxon(d, zero_method="pratt").pvalue),
            "p_sign": float(binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue), "p_permutation": perm(d),
            "by_session": {int(s): round(d[se == s].mean(), 3) for s in (1, 2)},
            "leave_one_style_out_mean": [round(min(d[st != s].mean() for s in set(st)), 3),
                                         round(max(d[st != s].mean() for s in set(st)), 3)],
            "leave_one_style_out_max_p": round(max(float(wilcoxon(d[st != s]).pvalue) for s in set(st)), 4)}


out = {"descriptives": {c: {q: {"mean": round(X[c, q].mean(), 2), "sd": round(X[c, q].std(ddof=1), 2),
                                "median": float(np.median(X[c, q])), "ci": ci(X[c, q])}
                            for q in ("melodi", "kalite")} for c in C}}
pairs = {"H1": ("seslestirici", "v2b"), "H2": ("zincir", "v2b"), "synth-cascade": ("seslestirici", "zincir"),
         "aligned-scratch": ("v2b", "sifirdan"), "cascade-scratch": ("zincir", "sifirdan"),
         "synth-real": ("seslestirici", "gercek")}
out["differences"] = {n: {q: full(X[a, q] - X[b, q]) for q in ("melodi", "kalite")} for n, (a, b) in pairs.items()}
# how much of each melody difference remains at equal audio quality: intercept of melody diff on quality diff
for n, (a, b) in pairs.items():
    dm, dq = X[a, "melodi"] - X[b, "melodi"], X[a, "kalite"] - X[b, "kalite"]

    def icpt(ix):
        return np.linalg.lstsq(np.c_[np.ones(len(ix)), dq[ix]], dm[ix], rcond=None)[0]
    b0 = icpt(np.arange(30))
    bs = np.array([icpt(rng.integers(0, 30, 30))[0] for _ in range(5000)])
    out["differences"][n]["melody_at_equal_quality"] = {
        "intercept": round(b0[0], 3), "slope": round(b0[1], 3), "ci": [round(x, 3) for x in np.percentile(bs, [2.5, 97.5])],
        "groups_with_equal_quality": int((dq == 0).sum())}
allm, allq = np.concatenate([X[c, "melodi"] for c in C[1:]]), np.concatenate([X[c, "kalite"] for c in C[1:]])
out["spearman_melody_quality_generated"] = round(float(spearmanr(allm, allq)[0]), 3)

# A8: byte-identical clips rated in two earlier blind tests (validation set)
R = "experiments/"
D = {"v2": R + "hibrit_v2_repa/", "a1": R + "iki_asamali_zincir/asama1_seslestirici/"}
P = {}
for n, d in D.items():
    k0 = json.load(open(d + "dinleme/cevap_anahtari.json", encoding="utf-8"))
    r0 = {r["id"]: r for r in csv.DictReader(open(d + "dinleme/puanlar_zeynep.csv", encoding="utf-8-sig"))}
    for i, k in k0.items():
        w = d + f"kesitler/dinleme/{k['condition']}/{k['group']}.wav"
        if os.path.exists(w) and k["condition"] in ("hibrit_v2", "sifirdan"):
            P.setdefault((k["condition"], hashlib.md5(open(w, "rb").read()).hexdigest()), {})[n] = (
                int(r0[i]["melodi"]), int(r0[i]["kalite"]))


def qwk(a, b, k=5):
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[int(x) - 1, int(y) - 1] += 1
    W = (np.arange(k)[:, None] - np.arange(k)) ** 2
    return float(1 - (W * O).sum() / (W * np.outer(O.sum(1), O.sum(0)) / O.sum()).sum())


def icc21(a, b):
    Y = np.c_[a, b].astype(float)
    n, k = Y.shape
    ms_r = k * Y.mean(1).var(ddof=1)
    ms_c = n * Y.mean(0).var(ddof=1)
    ms_e = ((Y - Y.mean(1, keepdims=True) - Y.mean(0) + Y.mean()) ** 2).sum() / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n))


out["retest"] = {}
for sel in ("all", "hibrit_v2", "sifirdan"):
    v = [x for (c, _), x in P.items() if len(x) == 2 and sel in ("all", c)]
    for qi, q in enumerate(("melodi", "kalite")):
        a, b = np.array([x["v2"][qi] for x in v]), np.array([x["a1"][qi] for x in v])
        bs = [icc21(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(4000)) if np.ptp(a[i]) or np.ptp(b[i])]
        out["retest"][f"{sel}/{q}"] = {"clips": len(v), "exact": round(float((a == b).mean()), 3),
                                       "within_1": round(float((abs(a - b) <= 1).mean()), 3),
                                       "mean_1": round(a.mean(), 3), "mean_2": round(b.mean(), 3),
                                       "sd_of_change": round((b - a).std(ddof=1), 3), "qwk": round(qwk(a, b), 3),
                                       "icc21": round(icc21(a, b), 3), "icc_ci": [round(x, 3) for x in np.nanpercentile(bs, [2.5, 97.5])],
                                       "p_shift": float(wilcoxon(b - a).pvalue) if np.any(a != b) else 1.0}

# A9: power for an independent test. Difference of listener l on group g: delta + u_l + v_g + e, listeners and groups both
# random. SD of a single difference = the observed one; its split and the listener SD are unknown -> scenarios.
# Var(mean) = u^2/L + v^2/G + e^2/(L k); t test with min(L, G) - 1 degrees of freedom (conservative), alpha 0.025
# (Holm's first step over two hypotheses), power from the noncentral t distribution.
from scipy.stats import nct, t as tdist  # noqa: E402
sd = max(out["differences"][h]["melodi"]["sd"] for h in ("H1", "H2"))
power = {"sd_single_difference": sd, "group_share_of_variance": 0.3, "groups_per_listener": 15, "alpha": 0.025, "table": []}
for groups in (30, 60):
    for delta in (0.5, 0.7):
        for ul in (0.3, 0.5, 0.8):
            for L in range(6, 81, 2):
                se_ = np.sqrt(ul ** 2 / L + 0.3 * sd ** 2 / groups + 0.7 * sd ** 2 / (L * 15))
                df = min(L, groups) - 1
                c = tdist.ppf(1 - 0.0125, df)
                pw = float(nct.sf(c, df, delta / se_) + nct.cdf(-c, df, delta / se_))
                power["table"].append({"groups": groups, "delta": delta, "sd_listener": ul, "listeners": L, "power": round(pw, 3)})
            need = [r["listeners"] for r in power["table"] if (r["groups"], r["delta"], r["sd_listener"]) == (groups, delta, ul) and r["power"] >= 0.8]
            power.setdefault("listeners_for_80_percent", {})[f"groups {groups}, delta {delta}, sd_listener {ul}"] = min(need) if need else None
out["power"] = power
json.dump(out, open(f"{OLCUM}/dinleme.json", "w"), indent=1)
print(json.dumps(power["listeners_for_80_percent"], indent=1))
