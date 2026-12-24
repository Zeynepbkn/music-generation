"""A6: are the differences in FAD-VGGish, FAD-CLAP, KAD (297 test tracks) larger than chance? For every pair of systems a
paired label-swap permutation test (the two clips of a track are exchanged with probability 1/2) and a delete-one-group
jackknife over artists (25 groups of artists; a track leaves the system and the reference set together) for a 95 % CI.
FAD is recomputed from the stored embeddings and must equal the published value.
    python experiments/revizyon_analizleri/kod/fad_test.py --olcu vggish|clap_fad|clap_kad"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
from ortak_r import ANA, OLCUM, OUT, ROOT, SYSTEMS, test_rows

ap = argparse.ArgumentParser()
ap.add_argument("--olcu", required=True)
ap.add_argument("--n", type=int, default=1000)
a_ = ap.parse_args()
os.chdir(ROOT)
Z = np.load(f"{OUT}/gomme/{a_.olcu}.npz")
E = {s: torch.tensor(Z[s], dtype=torch.float64, device="cuda") for s in SYSTEMS}  # tracks x windows x dim
N = len(E["gercek"])
artist = [r["artist"] for r in sorted(test_rows(), key=lambda r: r["track_id"])]
rng = np.random.default_rng(0)
ua = rng.permutation(sorted(set(artist)))
grp = {x: i % 25 for i, x in enumerate(ua)}
G = np.array([grp[x] for x in artist])


def sums(e):  # per-track sufficient statistics
    return e.sum(1), torch.einsum("twi,twj->tij", e, e)


def gauss(m, S, n):
    mu = m / n
    return mu, (S - n * torch.outer(mu, mu)) / (n - 1)


def psd_sqrt(C):
    w, V = torch.linalg.eigh(C)
    return (V * w.clamp(min=0).sqrt()) @ V.T


if a_.olcu != "clap_kad":
    W = E["gercek"].shape[1]
    ST = {s: sums(E[s]) for s in SYSTEMS}
    eye = torch.eye(E["gercek"].shape[2], device="cuda", dtype=torch.float64)

    def ref(keep):
        k = torch.tensor(keep, device="cuda")
        mu, C = gauss(ST["gercek"][0][k].sum(0), ST["gercek"][1][k].sum(0), len(keep) * W)
        return mu, C, psd_sqrt(C)

    def dist(m, S, n, R):
        mu, C = gauss(m, S, n)
        ev = torch.linalg.eigvalsh(R[2] @ C @ R[2])
        return float(((mu - R[0]) ** 2).sum() + torch.trace(C) + torch.trace(R[1]) - 2 * ev.clamp(min=0).sqrt().sum())

    ALL = np.arange(N)
    R0 = ref(ALL)

    def value(s, keep, R):
        k = torch.tensor(keep, device="cuda")
        return dist(ST[s][0][k].sum(0), ST[s][1][k].sum(0), len(keep) * W, R)

    def perm_pair(a, b, n):
        ma, mb, Sa, Sb = ST[a][0], ST[b][0], ST[a][1], ST[b][1]
        tm, tS = (ma + mb).sum(0), Sa.sum(0) + Sb.sum(0)
        dm, dS = ma - mb, (Sa - Sb).reshape(N, -1)
        out = []
        for _ in range(n):
            z = torch.tensor(rng.integers(0, 2, N), device="cuda", dtype=torch.float64)
            m1, S1 = mb.sum(0) + z @ dm, Sb.sum(0) + (z @ dS).reshape(tS.shape)
            out.append(dist(m1, S1, N * W, R0) - dist(tm - m1, tS - S1, N * W, R0))
        return np.array(out)
else:
    flat = {s: E[s].reshape(-1, E[s].shape[2]) for s in SYSTEMS}
    sigma = json.load(open(f"{ANA}/olcumler/olcum.json"))["sigma"]
    W = E["gercek"].shape[1]

    def K(x, y):  # track x track sums of the kernel
        k = torch.exp(-torch.cdist(x, y) ** 2 / (2 * sigma ** 2))
        return k.reshape(N, W, N, W).sum((1, 3)), torch.diagonal(k).reshape(N, W).sum(1)
    ALL = np.arange(N)
    KR = K(flat["gercek"], flat["gercek"])[0]
    KXR = {s: K(flat[s], flat["gercek"])[0] for s in SYSTEMS}
    KXX = {s: K(flat[s], flat[s])[0] for s in SYSTEMS}

    def value(s, keep, R=None):
        k = torch.tensor(keep, device="cuda")
        n = len(keep) * W
        xx = KXX[s][k][:, k].sum() - n
        rr = KR[k][:, k].sum() - n
        return float(1000 * ((xx + rr) / (n * (n - 1)) - 2 * KXR[s][k][:, k].sum() / n ** 2))

    def ref(keep):
        return None
    R0 = None

    def perm_pair(a, b, n):
        kab = K(flat[a], flat[b])[0]
        out, M = [], N * W
        za = torch.tensor(rng.integers(0, 2, (n, N)), device="cuda", dtype=torch.float64)
        ra, rb = KXR[a].sum(1), KXR[b].sum(1)
        for z in za:
            w = 1 - z
            s1 = z @ KXX[a] @ z + w @ KXX[b] @ w + 2 * z @ kab @ w
            s2 = w @ KXX[a] @ w + z @ KXX[b] @ z + 2 * w @ kab @ z
            c = (z @ ra + w @ rb) - (w @ ra + z @ rb)
            out.append(float(1000 * ((s1 - s2) / (M * (M - 1)) - 2 * c / M ** 2)))
        return np.array(out)

full = {s: value(s, ALL, R0) for s in SYSTEMS[1:]}
jk = []
for g in range(25):
    keep = ALL[G != g]
    R = ref(keep)
    jk.append({s: value(s, keep, R) for s in SYSTEMS[1:]})
from scipy.stats import t as tdist  # noqa: E402
tq = tdist.ppf(0.975, 24)


def jse(f0, fs):
    fs = np.array(fs)
    return float(np.sqrt(24 / 25 * ((fs - fs.mean()) ** 2).sum()))


res = {"values": {s: {"value": full[s], "ci": [full[s] - tq * jse(0, [j[s] for j in jk]), full[s] + tq * jse(0, [j[s] for j in jk])]}
                  for s in full}, "pairs": {}}
PAIRS = [("seslestirici", "v2b"), ("zincir", "v2b"), ("seslestirici", "zincir"), ("v2b", "sifirdan"), ("zincir", "sifirdan"), ("v2b", "v2")]
for a, b in PAIRS:
    d = full[a] - full[b]
    p = perm_pair(a, b, a_.n)
    se = jse(0, [j[a] - j[b] for j in jk])
    res["pairs"][f"{a}-{b}"] = {"diff": d, "ci": [d - tq * se, d + tq * se], "p_perm": float((np.sum(abs(p) >= abs(d)) + 1) / (len(p) + 1))}
    print(a, b, res["pairs"][f"{a}-{b}"], flush=True)
print({s: round(v["value"], 3) for s, v in res["values"].items()})
json.dump(res, open(f"{OLCUM}/anlamlilik_{a_.olcu}.json", "w"), indent=1)
