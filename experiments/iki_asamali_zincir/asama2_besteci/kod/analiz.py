"""asama2_besteci §5: the pre-registered decision from the main blind listening, plus the reported piano check.

Single primary hypothesis (no multiplicity correction): H1 = zincir - hibrit_v2 on melodi, per group, two-sided
Wilcoxon, alpha 0.05; pass needs a significant positive difference with mean >= +0.5; needs >= 16 complete groups.
Reported only: zincir - hibrit_v2 kalite/stil, zincir - sifirdan (all questions), every condition - gercek; piano page
(when rated): besteci_piyano - gercek_piyano melodi.
Writes dinleme/sonuc_<listener>.json.
    python experiments/iki_asamali_zincir/asama2_besteci/kod/analiz.py --listener zeynep"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak2 import LISTEN2, PIANO2, Log, prereg_sha  # noqa: E402

QUESTIONS = ("melodi", "kalite", "stil")
CONDITIONS = ("gercek", "zincir", "hibrit_v2", "sifirdan")


def compare(a, b):
    d = np.array(a, float) - np.array(b, float)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    return {"mean_diff": round(float(d.mean()), 3), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
            "lower": int((d < 0).sum()), "p": p}


def decide(h1):
    """on_kayit §5 decision table (PLAN.md §3)."""
    if h1["p"] < 0.05 and h1["mean_diff"] < 0:
        return "Daha kötü: sonuç raporlanır -> ince ayar yolu"
    if h1["p"] < 0.05 and h1["mean_diff"] >= 0.5:
        return "Geçti: zincir arayüze eklenir ve makaleye girer"
    if h1["p"] < 0.05:
        return "Küçük: anlamlı ama +0,5'ten küçük; raporlanır, sonraki adıma kullanıcı karar verir"
    return "Geçmedi: sonuç raporlanır -> ince ayar yolu"


def load(folder, listener, questions):
    with open(os.path.join(folder, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    path = os.path.join(folder, f"puanlar_{listener}.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8-sig") as f:
        ratings = {r["id"]: r for r in csv.DictReader(f)}
    groups = {}
    for clip_id, info in key.items():
        r = ratings.get(clip_id, {})
        groups.setdefault(clip_id.rsplit("_", 1)[0], {})[info["condition"]] = {q: r.get(q) for q in questions}
    return {g: v for g, v in groups.items() if all(x[q] for x in v.values() for q in questions)}, len(groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listener", required=True)
    p.add_argument("--klasor", default=LISTEN2, help="code test only: another listening folder")
    p.add_argument("--piyano", default=PIANO2, help="code test only: another piano folder")
    args = p.parse_args()
    log = Log()
    complete, n_groups = load(args.klasor, args.listener, QUESTIONS)
    result = {"preregistration_sha256": prereg_sha(), "listener": args.listener,
              "complete_groups": len(complete), "groups": n_groups}
    if len(complete) < 16:
        result["decision"] = f"analiz yapılmadı: yalnızca {len(complete)} tam grup (< 16)"
    else:
        names = sorted(complete)
        score = {c: {q: [int(complete[g][c][q]) for g in names] for q in QUESTIONS} for c in CONDITIONS}
        mean = {c: {q: round(float(np.mean(score[c][q])), 3) for q in QUESTIONS} for c in CONDITIONS}
        h1 = compare(score["zincir"]["melodi"], score["hibrit_v2"]["melodi"])
        reported = {f"zincir - hibrit_v2 {q}": compare(score["zincir"][q], score["hibrit_v2"][q]) for q in ("kalite", "stil")}
        reported.update({f"zincir - sifirdan {q}": compare(score["zincir"][q], score["sifirdan"][q]) for q in QUESTIONS})
        reported.update({f"{c} - gercek {q}": compare(score[c][q], score["gercek"][q])
                         for c in CONDITIONS[1:] for q in QUESTIONS})
        same = sum(len({complete[g][c][q] for q in QUESTIONS}) == 1 for g in names for c in CONDITIONS)
        result.update(mean=mean, H1_zincir_eksi_hibrit_v2_melodi=h1, reported=reported,
                      clips_with_one_score_for_all_questions=f"{same}/{len(names) * len(CONDITIONS)}",
                      decision=decide(h1))
    piano = load(args.piyano, args.listener, ("melodi",)) if os.path.exists(os.path.join(args.piyano, "cevap_anahtari.json")) else None
    if piano:
        done, total = piano
        names = sorted(done)
        b = [int(done[g]["besteci_piyano"]["melodi"]) for g in names]
        r = [int(done[g]["gercek_piyano"]["melodi"]) for g in names]
        result["piyano_kontrolu"] = {"complete_groups": len(done), "groups": total,
                                     "mean": {"besteci_piyano": round(float(np.mean(b)), 3) if b else None,
                                              "gercek_piyano": round(float(np.mean(r)), 3) if r else None},
                                     "besteci_piyano - gercek_piyano melodi": compare(b, r) if len(b) >= 2 else None}
    with open(os.path.join(args.klasor, f"sonuc_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"analiz: {args.listener} groups={len(complete)} -> {result['decision']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
