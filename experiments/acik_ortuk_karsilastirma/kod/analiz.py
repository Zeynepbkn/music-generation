"""acik_ortuk_karsilastirma §5: the pre-registered decision from the blind listening (both sessions together).

H1 = seslestirici - v2b, H2 = zincir - v2b, on melodi; per group difference, two-sided Wilcoxon signed-rank (scipy
default: zero differences dropped), Holm over the two, alpha 0.05. Needs >= 24 complete groups (of 30).
Outcome per hypothesis (on_kayit §5 table): Holm p < 0.05 and mean >= +0.5 -> "Açık yol daha iyi";
Holm p < 0.05 and mean <= -0.5 -> "Örtük hizalama daha iyi"; otherwise "Fark gösterilemedi".
Reported only (no Holm, "keşif amaçlı"): zincir - sifirdan, v2b - sifirdan, seslestirici - zincir (melodi), H1/H2 on
kalite, every system - gercek; for every difference a 95 % bootstrap CI over groups (10,000 resamples, seed 0);
how many clips got the same score for both questions.
Reads dinleme/cevap_anahtari.json and dinleme/puanlar_<listener>_oturum<k>.csv. Writes dinleme/sonuc_<listener>.json.
    python experiments/acik_ortuk_karsilastirma/kod/analiz.py --listener zeynep"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CONDITIONS, LISTEN, Log, prereg_sha  # noqa: E402

QUESTIONS = ("melodi", "kalite")  # no style question (on_kayit §9)
MIN_GROUPS, ALPHA, MARGIN = 24, 0.05, 0.5
PRIMARY = {"H1": ("seslestirici", "v2b"), "H2": ("zincir", "v2b")}


def bootstrap_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def compare(a, b):
    d = np.array(a, float) - np.array(b, float)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    return {"mean_diff": round(float(d.mean()), 3), "ci95": bootstrap_ci(d), "higher": int((d > 0).sum()),
            "equal": int((d == 0).sum()), "lower": int((d < 0).sum()), "p": p}


def holm(tests):
    names = sorted(tests, key=lambda t: tests[t]["p"])
    running = 0.0
    for rank, name in enumerate(names):
        running = max(running, min(1.0, (len(names) - rank) * tests[name]["p"]))
        tests[name]["p_holm"] = running


def outcome(t):
    if t["p_holm"] < ALPHA and t["mean_diff"] >= MARGIN:
        return "Açık yol daha iyi"
    if t["p_holm"] < ALPHA and t["mean_diff"] <= -MARGIN:
        return "Örtük hizalama daha iyi"
    return "Fark gösterilemedi"


def load(folder, listener):
    with open(os.path.join(folder, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    ratings = {}
    for path in sorted(glob.glob(os.path.join(folder, f"puanlar_{listener}_oturum*.csv"))):
        with open(path, encoding="utf-8-sig") as f:
            ratings.update({r["id"]: r for r in csv.DictReader(f)})
    groups = {}
    for clip_id, info in key.items():
        r = ratings.get(clip_id, {})
        groups.setdefault(info["group"], {})[info["condition"]] = {q: r.get(q) for q in QUESTIONS}
    complete = {g: v for g, v in groups.items()
                if set(v) == set(CONDITIONS) and all(x[q] for x in v.values() for q in QUESTIONS)}
    return complete, len(groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listener", required=True)
    p.add_argument("--klasor", default=LISTEN, help="code test only: another listening folder")
    args = p.parse_args()
    log = Log()
    complete, n_groups = load(args.klasor, args.listener)
    result = {"preregistration_sha256": prereg_sha(), "listener": args.listener, "complete_groups": len(complete),
              "groups": n_groups}
    if len(complete) < MIN_GROUPS:
        result["decision"] = f"karar verilmedi: yalnızca {len(complete)} tam grup (< {MIN_GROUPS})"
    else:
        names = sorted(complete)
        score = {c: {q: [int(complete[g][c][q]) for g in names] for q in QUESTIONS} for c in CONDITIONS}
        result["mean"] = {c: {q: round(float(np.mean(score[c][q])), 3) for q in QUESTIONS} for c in CONDITIONS}
        primary = {h: compare(score[a]["melodi"], score[b]["melodi"]) for h, (a, b) in PRIMARY.items()}
        holm(primary)
        for h, t in primary.items():
            t["comparison"] = f"{PRIMARY[h][0]} - {PRIMARY[h][1]}, melodi"
            t["outcome"] = outcome(t)
        result["primary"] = primary
        reported = {f"{a} - {b} melodi": compare(score[a]["melodi"], score[b]["melodi"])
                    for a, b in (("zincir", "sifirdan"), ("v2b", "sifirdan"), ("seslestirici", "zincir"))}
        reported.update({f"{a} - {b} {q}": compare(score[a][q], score[b][q])
                         for a, b in PRIMARY.values() for q in ("kalite",)})
        reported.update({f"{c} - gercek {q}": compare(score[c][q], score["gercek"][q])
                         for c in CONDITIONS[1:] for q in QUESTIONS})
        result["reported_exploratory"] = reported
        same = sum(len({complete[g][c][q] for q in QUESTIONS}) == 1 for g in names for c in CONDITIONS)
        result["clips_with_one_score_for_all_questions"] = f"{same}/{len(names) * len(CONDITIONS)}"
        result["decision"] = {h: primary[h]["outcome"] for h in PRIMARY}
    with open(os.path.join(args.klasor, f"sonuc_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"analiz: {args.listener} groups={len(complete)} -> {result['decision']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
