"""Step 8 of the pretrained-model pilot: the pre-registered decision (on_kayit_karar_kurali.md).

Reads dinleme/puanlar_<listener>.csv and dinleme/cevap_anahtari.json (and olcumler/ozet.json for E1), writes
dinleme/sonuc_<listener>.json. Run from the project root with the project environment:
    python experiments/hazir_model_pilotu/kod/analiz.py --listener zeynep"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CONDITIONS, LISTEN, MEASURES, Log, prereg_sha  # noqa: E402

QUESTIONS = ("melodi", "kalite", "stil")
MIN_GROUPS = 16


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listener", default="zeynep")
    args = p.parse_args()
    log = Log()
    with open(os.path.join(LISTEN, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(os.path.join(LISTEN, f"puanlar_{args.listener}.csv"), encoding="utf-8-sig") as f:
        ratings = {r["id"]: r for r in csv.DictReader(f)}

    groups = collections.defaultdict(dict)
    for clip, info in key.items():
        r = ratings.get(clip, {})
        if all(r.get(q) for q in QUESTIONS):
            groups[info["clip"]][info["condition"]] = {q: int(r[q]) for q in QUESTIONS}
    complete = sorted(g for g, v in groups.items() if len(v) == len(CONDITIONS))
    result = {"preregistration_sha256": prereg_sha(), "listener": args.listener, "complete_groups": len(complete)}
    if len(complete) < MIN_GROUPS:
        result["decision"] = f"analiz yapilmadi: {len(complete)} tam grup (< {MIN_GROUPS})"
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    score = {(c, q): np.array([groups[g][c][q] for g in complete]) for c in CONDITIONS for q in QUESTIONS}
    result["mean"] = {c: {q: float(score[(c, q)].mean()) for q in QUESTIONS} for c in CONDITIONS}

    def compare(a, b, q):
        d = score[(a, q)] - score[(b, q)]
        pv = float(wilcoxon(score[(a, q)], score[(b, q)]).pvalue) if np.any(d) else 1.0
        return {"mean_diff": float(d.mean()), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
                "lower": int((d < 0).sum()), "p": pv}

    main_tests = {"A1": compare("ace_lora", "ace_sifir", "stil"), "A2": compare("ace_lora", "sifirdan", "melodi"),
                  "A3": compare("ace_lora", "sifirdan", "kalite")}
    for name, ph in zip(main_tests, holm([t["p"] for t in main_tests.values()])):
        main_tests[name]["p_holm"] = ph
        main_tests[name]["significant"] = bool(ph < 0.05)
    k1 = compare("ace_lora", "ace_sifir", "kalite")
    k1["passes"] = bool(k1["mean_diff"] >= -0.5)
    with open(os.path.join(MEASURES, "ozet.json"), encoding="utf-8") as f:
        e1_memorisation = json.load(f)["E1_memorisation"]
    result.update({"main": main_tests, "K1": k1, "E1_memorisation": e1_memorisation,
                   "reported": {f"{a}-{b} {q}": compare(a, b, q)
                                for a, b in (("ace_sifir", "sifirdan"), ("ace_lora", "gercek"), ("ace_sifir", "gercek"),
                                             ("sifirdan", "gercek"))
                                for q in QUESTIONS}})

    a1 = main_tests["A1"]
    if not k1["passes"]:
        decision = "Bozulma: ace_lora kalitesi ace_sifir'den 0,5'ten fazla dusuk; uyarlama iddia edilmez"
    elif e1_memorisation:
        decision = "Ezberleme: E1 gecmedi; uyarlama iddia edilmez"
    elif a1["significant"] and a1["mean_diff"] > 0:
        decision = "Uyarlaniyor: tam ACE-Step egitimi planlanir, Stable Audio 3 B bolumu ayni protokolle"
    elif a1["mean_diff"] >= 0 and not a1["significant"]:
        decision = "Kismi: tek yeniden deneme (epoch x2, <= 16 sa), baska her sey ayni"
    else:
        decision = "Uyarlanmiyor: bu ayarla LoRA birakilir, Stable Audio 3 B bolumu denenir"
    a2, a3 = main_tests["A2"], main_tests["A3"]
    pos = [n for n, t in (("melodi", a2), ("kalite", a3)) if t["significant"] and t["mean_diff"] > 0]
    track = ("ince ayarli hazir model, sifirdan modelden melodi ve kalitede onde" if len(pos) == 2 else
             f"yalniz {pos[0]} icin onde" if pos else "2. yol ile 1. yol arasinda fark gosterilemedi")
    result.update({"decision": decision, "track_comparison": track})
    with open(os.path.join(LISTEN, f"sonuc_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"analiz: {args.listener} groups={len(complete)} -> {decision} | {track}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
