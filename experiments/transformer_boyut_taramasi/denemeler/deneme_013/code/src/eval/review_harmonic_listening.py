"""Join the melody/drums listening ratings with the harmonic/percussive measurements and check whether the numbers
follow the ear: mean ratings per condition and Spearman correlations between each measure and the rating it should track."""
import argparse
import csv
import json
import os

import numpy as np
import yaml
from scipy.stats import spearmanr, wilcoxon

CONDITIONS = ("orijinal", "mel_griffinlim", "gercek_tokenler", "etiketli", "etiketsiz")
RATINGS = ("melody", "drums", "noise")
GENERATED = ("etiketli", "etiketsiz")
# neighbouring steps of the chain, compared on the same tracks
STEPS = (("orijinal", "mel_griffinlim"), ("mel_griffinlim", "gercek_tokenler"), ("gercek_tokenler", "etiketli"),
         ("etiketli", "etiketsiz"))
# measure -> rating it should follow, and the expected sign
PAIRS = (("chroma_clarity", "melody", "+"), ("pitch_change", "melody", "+"), ("pitch_change", "noise", "-"), ("harmonic_ratio", "melody", "+"), ("harmonic_ratio", "drums", "-"),
         ("flatness", "noise", "+"), ("quiet_fraction", "melody", "-"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="experiments/<name>/config.yaml")
    p.add_argument("--ratings", required=True, help="CSV downloaded from the listening page")
    p.add_argument("--listener", default="dinleyici1", help="kept with the results; one file per listener")
    args = p.parse_args()
    out = os.path.dirname(args.config)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    name = cfg["name"]
    # sets made by pitch_change_validation.py name their own conditions; the defaults are the first set's
    conditions, generated = cfg.get("conditions", CONDITIONS), cfg.get("generated", GENERATED)
    steps = [tuple(s) for s in cfg.get("steps", STEPS)]

    with open(os.path.join(out, "olcumler", "kesitler.csv"), encoding="utf-8", newline="") as f:
        clips = {r["id"]: r for r in csv.DictReader(f)}
    with open(args.ratings, encoding="utf-8-sig", newline="") as f:
        ratings = [r for r in csv.DictReader(f) if any(r[k] for k in RATINGS)]  # a skipped question is left out

    rows = []
    for r in ratings:
        c = clips[r["id"]]
        rows.append({"listener": args.listener, "id": r["id"], "condition": c["condition"], "style": c["style"],
                     "track_id": c["track_id"], **{k: int(r[k]) if r[k] else None for k in RATINGS},
                     "split_ok": r.get("split_ok", ""),
                     **{m: float(c[m]) for m in ("harmonic_ratio", "chroma_clarity", "pitch_change", "flatness", "quiet_fraction")},
                     "note": r["note"]})
    listening = os.path.join(out, "dinleme")
    with open(os.path.join(listening, f"ratings_{args.listener}.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"set": name, "listener": args.listener, "rated": len(rows), "of": len(clips), "per_condition": {},
               "chain_tests": {}, "correlations": {}, "split_ok": {}}
    for c in conditions:
        group = [r for r in rows if r["condition"] == c]
        if group:
            summary["per_condition"][c] = {"clips": len(group), **{
                k: float(np.mean([r[k] for r in group if r[k] is not None])) for k in RATINGS}}
    by = {(r["track_id"], r["condition"]): r for r in rows}
    for a, b in steps:
        for k in RATINGS:
            pairs = [(by[t, a][k], by[t, b][k]) for t, c in by if c == a and (t, b) in by
                     and by[t, a][k] is not None and by[t, b][k] is not None]
            if not pairs:
                continue
            diff = [y - x for x, y in pairs]
            pvalue = float(wilcoxon(diff).pvalue) if any(diff) else 1.0
            summary["chain_tests"][f"{a}->{b}:{k}"] = {"n": len(pairs), "mean_diff": float(np.mean(diff)), "p": pvalue}
    # over all clips, and within real and generated clips separately: the all-clips number is mostly the
    # real-vs-generated gap, the within-group numbers show whether the measure follows the ear inside a group
    groups = {"all": rows, "real": [r for r in rows if r["condition"] not in generated],
              "generated": [r for r in rows if r["condition"] in generated]}
    for measure, rating, sign in PAIRS:
        entry = {"expected": sign}
        for g, group in groups.items():
            group = [r for r in group if r[rating] is not None]
            x, y = [r[measure] for r in group], [r[rating] for r in group]
            rho, pvalue = spearmanr(x, y) if len(set(x)) > 1 and len(set(y)) > 1 else (float("nan"), float("nan"))
            entry[g] = {"rho": float(rho), "p": float(pvalue), "n": len(group)}
        summary["correlations"][f"{measure}~{rating}"] = entry
    answered = [r["split_ok"] for r in rows if r["split_ok"]]
    summary["split_ok"] = {v: answered.count(v) for v in ("evet", "kismen", "hayir")}
    with open(os.path.join(listening, f"ozet_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"rated {len(rows)}/{len(clips)}")
    for c, s in summary["per_condition"].items():
        print(f"{c:<16} " + "  ".join(f"{k}={s[k]:.2f}" for k in RATINGS))
    for key, s in summary["chain_tests"].items():
        print(f"{key:<36} n={s['n']}  diff={s['mean_diff']:+.2f}  p={s['p']:.3f}")
    for key, s in summary["correlations"].items():
        print(f"{key:<26} expected {s['expected']}  " + "  ".join(
            f"{g} rho={s[g]['rho']:+.2f} p={s[g]['p']:.3f}" for g in groups))
    print("split ok:", summary["split_ok"])


if __name__ == "__main__":
    main()
