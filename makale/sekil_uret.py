"""Figures of the paper (makale/main.tex) from the experiment files; nothing is typed in by hand.
    python -X utf8 makale/sekil_uret.py
-> makale/figures/{training_curves,listening_scores,paired_differences}.pdf"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments", "acik_ortuk_karsilastirma")
sys.path.insert(0, os.path.join(EXP, "kod"))
from analiz import load  # noqa: E402

OUT = os.path.join(ROOT, "makale", "figures")
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#2b2b2b", "#d9d9d9"  # reference palette slots 1-2
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
ORDER = [("gercek", "Real"), ("seslestirici", "Synthesizer\n(real notes)"), ("v2b", "Aligned\nmodel"),
         ("zincir", "Cascade"), ("sifirdan", "From\nscratch")]


def val_curve(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[int(r["step"])] = float(r["val_flow"])  # a resumed run repeats steps: keep the last
    steps = sorted(s for s in rows if s > 0)
    return np.array(steps), np.array([rows[s] for s in steps])


def training_curves():
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for name, folder, color, style in (("Preliminary aligned model", "hibrit_v2_repa", ORANGE, "--"),
                                        ("Aligned model", "acik_ortuk_karsilastirma", BLUE, "-")):
        s, v = val_curve(os.path.join(ROOT, "experiments", folder, "egriler", "val_kaybi.csv"))
        ax.plot(s / 1000, v, style, color=color, lw=1.6, label=name)
    ax.set_xlabel("Training step (thousands)")
    ax.set_ylabel("Validation flow-matching loss")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "training_curves.pdf"))
    fig.savefig(os.path.join(OUT, "training_curves.png"), dpi=200)


def bootstrap(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def listening():
    complete, _ = load(os.path.join(EXP, "dinleme"), "zeynep")
    groups = sorted(complete)
    score = {c: {q: np.array([int(complete[g][c][q]) for g in groups]) for q in ("melodi", "kalite")}
             for c, _ in ORDER}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = np.arange(len(ORDER))
    for k, (q, label, color, hatch) in enumerate((("melodi", "Melody", BLUE, None),
                                                  ("kalite", "Audio quality", ORANGE, "////"))):
        means = [score[c][q].mean() for c, _ in ORDER]
        ci = np.array([bootstrap(score[c][q]) for c, _ in ORDER])
        pos = x + (k - 0.5) * 0.36
        ax.bar(pos, means, 0.34, color=color, hatch=hatch, edgecolor="white", lw=0.5, label=label, zorder=2)
        ax.errorbar(pos, means, yerr=[np.array(means) - ci[:, 0], ci[:, 1] - np.array(means)], fmt="none",
                    ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    ax.set_xticks(x, [lab for _, lab in ORDER], fontsize=7)
    ax.set_ylim(1, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_ylabel("Mean rating (1-5), 30 groups")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "listening_scores.pdf"))
    fig.savefig(os.path.join(OUT, "listening_scores.png"), dpi=200)
    return score


def paired(score):
    tests = (("H1: synthesizer\n$-$ aligned model", score["seslestirici"]["melodi"] - score["v2b"]["melodi"]),
             ("H2: cascade\n$-$ aligned model", score["zincir"]["melodi"] - score["v2b"]["melodi"]))
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for ax, (title, d) in zip(axes, tests):
        vals, counts = np.unique(d, return_counts=True)
        ax.bar(vals, counts, 0.7, color=[BLUE if v > 0 else ORANGE if v < 0 else "#9a9a9a" for v in vals],
               edgecolor="white", lw=0.5, zorder=2)
        lo, hi = bootstrap(d)
        ax.axvline(0, color=INK, lw=0.6)
        ax.axvline(d.mean(), color=INK, lw=1.2, ls="--")
        ax.axvspan(lo, hi, color="#bdbdbd", alpha=0.35, lw=0, zorder=1)
        ax.set_title(f"{title}\nmean {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]", fontsize=7)
        ax.set_xticks(range(-3, 4))
        ax.set_xlim(-3.6, 3.6)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    axes[0].set_ylabel("Groups")
    fig.supxlabel("Difference in melody rating per group", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "paired_differences.pdf"))
    fig.savefig(os.path.join(OUT, "paired_differences.png"), dpi=200)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    training_curves()
    paired(listening())
    print("figures ->", OUT)
