"""hibrit_v2_repa §5: the pre-registered decision from the blind listening.

H1 = hibrit_v2 - sifirdan on melodi, H2 = hibrit_v2 - sifirdan on kalite; per group, two-sided Wilcoxon, Holm over
the two, alpha 0.05. Reported, not part of the decision: hibrit_v2 - sifirdan stil, hibrit_v2 - hibrit_v1 (all
questions), every condition - gercek. Needs >= 16 complete groups. Writes dinleme/sonuc_<listener>.json.
    python experiments/hibrit_v2_repa/kod/analiz.py --listener zeynep"""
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
CONDITIONS = ("gercek", "sifirdan", "hibrit_v1", "hibrit_v2")


def compare(a, b):
    d = np.array(a, float) - np.array(b, float)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    return {"mean_diff": round(float(d.mean()), 3), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
            "lower": int((d < 0).sum()), "p": p}


def decide(h1, h2):
    """§5 decision table (H1 melodi, H2 kalite)."""
    sig = lambda t: t["p_holm"] < 0.05  # noqa: E731
    if (sig(h1) and h1["mean_diff"] < 0) or (sig(h2) and h2["mean_diff"] < 0):
        return "Daha kötü: bu kurulum bırakılır"
    if sig(h1) and h1["mean_diff"] >= 0.5:
        return "Melodi iyileşti: hibrit v2 arayüze eklenir; sonraki adım ayrıştırma (boyut / REPA) ve daha çok veri"
    if sig(h1):
        return "Küçük iyileşme: melodi farkı anlamlı ama +0,5'ten küçük; raporlanır, arayüze eklenmez"
    if sig(h2):
        return "Kısmi: ses kalitesi iyileşti, melodi iyileşmedi; melodi için ayrı sinyal (planlayıcı) gerekir"
    return "Fark gösterilemedi: ölçek + REPA bu veriyle yetmedi; sonraki aday veri büyütme"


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
        tests = {"H1 hibrit_v2 - sifirdan melodi": compare(score["hibrit_v2"]["melodi"], score["sifirdan"]["melodi"]),
                 "H2 hibrit_v2 - sifirdan kalite": compare(score["hibrit_v2"]["kalite"], score["sifirdan"]["kalite"])}
        running = 0.0
        for rank, name in enumerate(sorted(tests, key=lambda t: tests[t]["p"])):  # Holm step-down, monotone
            running = max(running, min(1.0, (len(tests) - rank) * tests[name]["p"]))
            tests[name]["p_holm"] = running
        reported = {"hibrit_v2 - sifirdan stil": compare(score["hibrit_v2"]["stil"], score["sifirdan"]["stil"])}
        reported.update({f"hibrit_v2 - hibrit_v1 {q}": compare(score["hibrit_v2"][q], score["hibrit_v1"][q])
                         for q in QUESTIONS})
        reported.update({f"{c} - gercek {q}": compare(score[c][q], score["gercek"][q])
                         for c in CONDITIONS[1:] for q in QUESTIONS})
        h1, h2 = tests.values()
        result.update(mean=mean, H=tests, reported=reported, decision=decide(h1, h2))
    with open(os.path.join(args.klasor, f"sonuc_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"analiz: {args.listener} groups={len(complete)} -> {result['decision']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
