"""LoRA v3, step 6 (v3/on_kayit_v3.md): the pre-registered decision from the final blind listening.

B1 = v3 - ace_sifir, B2 = v3 - v2 on stil per group, two-sided Wilcoxon, Holm over the two; guard K = mean kalite
v3 - ace_sifir >= -0.5. Needs >= 16 complete groups. Writes v3/dinleme/sonuc_<listener>.json.
    python experiments/hazir_model_pilotu/kod/v3_analiz.py --listener zeynep"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import V3_LISTEN, V3_PREREG, prereg_sha, v3_log  # noqa: E402
from v2_analiz import QUESTIONS, compare  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listener", required=True)
    args = p.parse_args()
    log = v3_log()
    with open(os.path.join(V3_LISTEN, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(os.path.join(V3_LISTEN, f"puanlar_{args.listener}.csv"), encoding="utf-8-sig") as f:
        ratings = {r["id"]: r for r in csv.DictReader(f)}
    groups = {}
    for clip_id, info in key.items():
        r = ratings.get(clip_id, {})
        groups.setdefault(clip_id.rsplit("_", 1)[0], {})[info["condition"]] = {q: r.get(q) for q in QUESTIONS}
    complete = {g: v for g, v in groups.items() if all(x[q] for x in v.values() for q in QUESTIONS)}
    result = {"preregistration_sha256": prereg_sha(V3_PREREG), "listener": args.listener,
              "complete_groups": len(complete), "groups": len(groups)}
    if len(complete) < 16:
        result["decision"] = f"analysis not run: only {len(complete)} complete groups (< 16)"
    else:
        names = sorted(complete)
        conditions = ("gercek", "ace_sifir", "v2", "v3")
        score = {c: {q: [int(complete[g][c][q]) for g in names] for q in QUESTIONS} for c in conditions}
        mean = {c: {q: round(float(np.mean(score[c][q])), 3) for q in QUESTIONS} for c in conditions}
        tests = {"B1 v3 - ace_sifir": compare(score["v3"]["stil"], score["ace_sifir"]["stil"]),
                 "B2 v3 - v2": compare(score["v3"]["stil"], score["v2"]["stil"])}
        running = 0.0
        for rank, name in enumerate(sorted(tests, key=lambda t: tests[t]["p"])):  # Holm step-down, monotone
            running = max(running, min(1.0, (len(tests) - rank) * tests[name]["p"]))
            tests[name]["p_holm"] = running
            tests[name]["significant"] = running < 0.05 and tests[name]["mean_diff"] > 0
        guard = compare(score["v3"]["kalite"], score["ace_sifir"]["kalite"])
        guard["passes"] = guard["mean_diff"] >= -0.5
        reported = {f"v2 - ace_sifir {q}": compare(score["v2"][q], score["ace_sifir"][q]) for q in QUESTIONS}
        reported.update({f"{c} - gercek {q}": compare(score[c][q], score["gercek"][q])
                         for c in ("ace_sifir", "v2", "v3") for q in QUESTIONS})
        result.update(mean=mean, B=tests, K=guard, reported=reported)
        if tests["B1 v3 - ace_sifir"]["significant"] and guard["passes"]:
            result["decision"] = "Tam veri uyarliyor: arayuzde varsayilan v3"
        elif guard["passes"] and mean["v3"]["stil"] >= mean["v2"]["stil"]:
            result["decision"] = "Fark gosterilemedi: arayuzde varsayilan v3 (ustunluk iddia edilmez)"
        else:
            result["decision"] = "Tam veri kazanc getirmedi: arayuzde varsayilan v2"
        if tests["B2 v3 - v2"]["significant"]:
            result["decision"] += "; tam veri 200 parcadan iyi (B2)"
    with open(os.path.join(V3_LISTEN, f"sonuc_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"v3_analiz: {args.listener} groups={len(complete)} -> {result['decision']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
