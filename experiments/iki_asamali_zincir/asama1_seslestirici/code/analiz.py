"""asama1_seslestirici §5: the pre-registered decision from the blind listening.

Single primary hypothesis (no multiplicity correction): H1 = seslestirici - hibrit_v2 on melodi, per group, two-sided
Wilcoxon, alpha 0.05, pass needs a significant positive difference with mean >= +0.5. Needs >= 16 complete groups.
Reported only: seslestirici - hibrit_v2 kalite/stil, seslestirici - sifirdan (all questions), every condition - gercek.
Writes dinleme/sonuc_<listener>.json.
    python experiments/iki_asamali_zincir/asama1_seslestirici/kod/analiz.py --listener zeynep"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import LISTEN, Log, prereg_sha  # noqa: E402

QUESTIONS = ("melodi", "kalite", "stil")
CONDITIONS = ("gercek", "seslestirici", "hibrit_v2", "sifirdan")


def compare(a, b):
    d = np.array(a, float) - np.array(b, float)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    return {"mean_diff": round(float(d.mean()), 3), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
            "lower": int((d < 0).sum()), "p": p}


def decide(h1):
    """on_kayit §5 decision table."""
    if h1["p"] < 0.05 and h1["mean_diff"] < 0:
        return "Daha kötü: iki aşamalı yol kapanır -> ince ayar"
    if h1["p"] < 0.05 and h1["mean_diff"] >= 0.5:
        return "Geçti: Aşama 2'nin (besteci) ön kaydı hazırlanır"
    if h1["p"] < 0.05:
        return "Küçük: anlamlı ama +0,5'ten küçük; raporlanır, Aşama 2'ye geçişe kullanıcı karar verir"
    return "Geçmedi: iki aşamalı yol kapanır -> ince ayar"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listener", required=True)
    p.add_argument("--klasor", default=LISTEN, help="code test only: another listening folder")
    args = p.parse_args()
    log = Log()
    with open(os.path.join(args.klasor, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(os.path.join(args.klasor, f"puanlar_{args.listener}.csv"), encoding="utf-8-sig") as f:
        ratings = {r["id"]: r for r in csv.DictReader(f)}
    groups = {}
    for clip_id, info in key.items():
        r = ratings.get(clip_id, {})
        groups.setdefault(clip_id.rsplit("_", 1)[0], {})[info["condition"]] = {q: r.get(q) for q in QUESTIONS}
    complete = {g: v for g, v in groups.items() if all(x[q] for x in v.values() for q in QUESTIONS)}
    result = {"preregistration_sha256": prereg_sha(), "listener": args.listener,
              "complete_groups": len(complete), "groups": len(groups)}
    if len(complete) < 16:
        result["decision"] = f"analiz yapılmadı: yalnızca {len(complete)} tam grup (< 16)"
    else:
        names = sorted(complete)
        score = {c: {q: [int(complete[g][c][q]) for g in names] for q in QUESTIONS} for c in CONDITIONS}
        mean = {c: {q: round(float(np.mean(score[c][q])), 3) for q in QUESTIONS} for c in CONDITIONS}
        h1 = compare(score["seslestirici"]["melodi"], score["hibrit_v2"]["melodi"])
        reported = {f"seslestirici - hibrit_v2 {q}": compare(score["seslestirici"][q], score["hibrit_v2"][q])
                    for q in ("kalite", "stil")}
        reported.update({f"seslestirici - sifirdan {q}": compare(score["seslestirici"][q], score["sifirdan"][q])
                         for q in QUESTIONS})
        reported.update({f"{c} - gercek {q}": compare(score[c][q], score["gercek"][q])
                         for c in CONDITIONS[1:] for q in QUESTIONS})
        same = sum(len({complete[g][c][q] for q in QUESTIONS}) == 1 for g in names for c in CONDITIONS)
        result.update(mean=mean, H1_seslestirici_eksi_hibrit_v2_melodi=h1, reported=reported,
                      clips_with_one_score_for_all_questions=f"{same}/{len(names) * len(CONDITIONS)}",
                      decision=decide(h1))
    with open(os.path.join(args.klasor, f"sonuc_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"analiz: {args.listener} groups={len(complete)} -> {result['decision']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
