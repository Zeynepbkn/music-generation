"""Hybrid pilot, step 6 (on_kayit_karar_kurali.md §6): the pre-registered decision from the final blind listening.

H1 = hibrit - sifirdan on kalite, H2 = hibrit - sifirdan on melodi, per group, two-sided Wilcoxon, Holm over the two,
alpha 0.05. Reported (not part of the decision): hibrit - sifirdan on stil, hibrit - ace_sifir on all three questions,
every condition - gercek. Needs >= 16 complete groups. Writes dinleme/sonuc_<listener>.json. Project environment:
    python experiments/hibrit_gizil_pilotu/kod/analiz.py --listener zeynep"""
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
CONDITIONS = ("gercek", "sifirdan", "hibrit", "ace_sifir")


def compare(a, b):
    d = np.array(a, float) - np.array(b, float)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    return {"mean_diff": round(float(d.mean()), 3), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
            "lower": int((d < 0).sum()), "p": p}


def decide(h1, h2):
    """§6 decision table. The table has no row for 'neither significant, a mean below 0'; that case is reported as
    'Fark gösterilemedi' with the same consequence (the from-scratch system stays) and flagged as outside the table."""
    pos = [t["p_holm"] < 0.05 and t["mean_diff"] > 0 for t in (h1, h2)]
    neg = [t["p_holm"] < 0.05 and t["mean_diff"] < 0 for t in (h1, h2)]
    if any(neg):
        return "İşe yaramadı: hibrit yol bu kurulumla bırakılır"
    if all(pos):
        return "Hibrit yol işe yarıyor: arayüze üçüncü sistem; sonraki adım uzun eğitim (ayrı ön kayıt)"
    if any(pos):
        return "Kısmi: arayüze eklenir; sonraki deney zayıf kalan yönü hedefler"
    if h1["mean_diff"] >= 0 and h2["mean_diff"] >= 0:
        return "Fark gösterilemedi: sıfırdan sistem olduğu gibi kalır"
    return "Fark gösterilemedi (tablo dışı: anlamsız negatif ortalama): sıfırdan sistem olduğu gibi kalır"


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
        tests = {"H1 hibrit - sifirdan kalite": compare(score["hibrit"]["kalite"], score["sifirdan"]["kalite"]),
                 "H2 hibrit - sifirdan melodi": compare(score["hibrit"]["melodi"], score["sifirdan"]["melodi"])}
        running = 0.0
        for rank, name in enumerate(sorted(tests, key=lambda t: tests[t]["p"])):  # Holm step-down, monotone
            running = max(running, min(1.0, (len(tests) - rank) * tests[name]["p"]))
            tests[name]["p_holm"] = running
        reported = {"hibrit - sifirdan stil": compare(score["hibrit"]["stil"], score["sifirdan"]["stil"])}
        reported.update({f"hibrit - ace_sifir {q}": compare(score["hibrit"][q], score["ace_sifir"][q]) for q in QUESTIONS})
        reported.update({f"{c} - gercek {q}": compare(score[c][q], score["gercek"][q])
                         for c in CONDITIONS[1:] for q in QUESTIONS})
        result.update(mean=mean, H=tests, reported=reported,
                      decision=decide(*tests.values()))
    with open(os.path.join(args.klasor, f"sonuc_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"analiz: {args.listener} groups={len(complete)} -> {result['decision']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
