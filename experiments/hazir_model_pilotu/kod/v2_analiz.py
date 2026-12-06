"""LoRA v2, step 8 (v2/on_kayit_v2.md): the pre-registered decision from the final blind listening.

B1/B2 = candidate - ace_sifir on stil per group, two-sided Wilcoxon, Holm over the candidates, alpha 0.05;
guard K = mean kalite difference >= -0.5. Needs >= 16 complete groups. Writes v2/dinleme/sonuc_<listener>.json.
    python experiments/hazir_model_pilotu/kod/v2_analiz.py --listener zeynep"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import V2_LISTEN, V2_PREREG, prereg_sha, v2_log  # noqa: E402

QUESTIONS = ("kalite", "stil")


def compare(a, b):
    d = np.array(a, float) - np.array(b, float)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    return {"mean_diff": round(float(d.mean()), 3), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
            "lower": int((d < 0).sum()), "p": p}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listener", required=True)
    args = p.parse_args()
    log = v2_log()
    with open(os.path.join(V2_LISTEN, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(os.path.join(V2_LISTEN, f"puanlar_{args.listener}.csv"), encoding="utf-8-sig") as f:
        ratings = {r["id"]: r for r in csv.DictReader(f)}
    groups = {}
    for clip_id, info in key.items():
        r = ratings.get(clip_id, {})
        groups.setdefault(clip_id.rsplit("_", 1)[0], {})[info["condition"]] = {q: r.get(q) for q in QUESTIONS}
    complete = {g: v for g, v in groups.items() if all(x[q] for x in v.values() for q in QUESTIONS)}
    conditions = sorted(next(iter(groups.values())))
    candidates = [c for c in conditions if c.startswith("v2_")]
    result = {"preregistration_sha256": prereg_sha(V2_PREREG), "listener": args.listener,
              "complete_groups": len(complete), "groups": len(groups)}
    if len(complete) < 16:
        result["decision"] = f"analysis not run: only {len(complete)} complete groups (< 16)"
    else:
        names = sorted(complete)
        score = {c: {q: [int(complete[g][c][q]) for g in names] for q in QUESTIONS} for c in conditions}
        result["mean"] = {c: {q: round(float(np.mean(score[c][q])), 3) for q in QUESTIONS} for c in conditions}
        tests = {c: compare(score[c]["stil"], score["ace_sifir"]["stil"]) for c in candidates}
        order = sorted(candidates, key=lambda c: tests[c]["p"])
        running = 0.0
        for rank, c in enumerate(order):  # Holm step-down, monotone
            running = max(running, min(1.0, (len(order) - rank) * tests[c]["p"]))
            tests[c]["p_holm"] = running
            tests[c]["significant"] = running < 0.05 and tests[c]["mean_diff"] > 0
        guard = {c: compare(score[c]["kalite"], score["ace_sifir"]["kalite"]) for c in candidates}
        for c in candidates:
            guard[c]["passes"] = guard[c]["mean_diff"] >= -0.5
        result.update(B=tests, K=guard, reported={
            f"{c} - gercek {q}": compare(score[c][q], score["gercek"][q]) for c in [*candidates, "ace_sifir"]
            for q in QUESTIONS})
        winners = [c for c in candidates if tests[c]["significant"] and guard[c]["passes"]]
        hopeful = [c for c in candidates if guard[c]["passes"] and result["mean"][c]["stil"] >= result["mean"]["ace_sifir"]["stil"]]
        if winners:
            best = max(winners, key=lambda c: result["mean"][c]["stil"])
            result["decision"] = f"Uyarlaniyor: {best}; tam egitim (3.001 parca, ayni ayarlar ve erken durdurma, ayni guc)"
        elif hopeful:
            result["decision"] = "Fark gosterilemedi: ayni ayarla tam veride tek deneme; arayuze ace_sifir"
        else:
            result["decision"] = "LoRA bu kurulumla birakilir: arayuze ace_sifir, Stable Audio 3 B bolumu"
    with open(os.path.join(V2_LISTEN, f"sonuc_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"v2_analiz: {args.listener} groups={len(complete)} -> {result['decision']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
