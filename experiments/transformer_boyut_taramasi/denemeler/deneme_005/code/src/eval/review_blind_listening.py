"""Join blind listening ratings with the answer key and summarise them per condition (real, tagged, untagged)."""
import argparse
import collections
import csv
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
from scipy.stats import binomtest, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.experiments import ROOT  # noqa: E402

CONDITIONS = ("gercek", "etiketli", "etiketsiz")
TOKEN_KINDS = {"gercek": "real", "etiketli": "conditional", "etiketsiz": "unconditional"}
QUIET_DB = -30  # a frame is quiet when its RMS is this far below the clip's 95th percentile


def quiet_fraction(path):
    wav, _ = sf.read(path)
    db = 20 * np.log10(librosa.feature.rms(y=wav, frame_length=2048, hop_length=512)[0] + 1e-9)
    return float((db - np.percentile(db, 95) < QUIET_DB).mean())


def token_stats(meta):
    """Per-clip token statistics from the diagnostics run the clips came from, keyed by (kind, track_id)."""
    path = os.path.join(ROOT, meta["run"], "diagnostics", "sampling", meta["sampling"], "generated.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["kind"], r["track_id"]): r for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ratings", required=True, help="CSV downloaded from the listening page")
    p.add_argument("--key-dir", required=True, help="experiments/<run>/listening/<set name>")
    p.add_argument("--listener", default="dinleyici1", help="kept with the results; one file per listener")
    args = p.parse_args()

    with open(os.path.join(args.key_dir, "key.csv"), encoding="utf-8", newline="") as f:
        key = {r["id"]: r for r in csv.DictReader(f)}
    with open(os.path.join(args.key_dir, "set.json"), encoding="utf-8") as f:
        meta = json.load(f)
    styles, tokens = meta["styles"], token_stats(meta)
    with open(args.ratings, encoding="utf-8-sig", newline="") as f:
        ratings = [r for r in csv.DictReader(f) if r["source"] and r["style"] and r["musicality"]]

    rows = []
    for r in ratings:
        k = key[r["id"]]
        rows.append({"listener": args.listener, "id": r["id"], "condition": k["condition"], "style": k["style"],
                     "track_id": k["track_id"], "source_guess": r["source"], "style_guess": r["style"],
                     "judged_real": int(r["source"] == "gercek"), "style_correct": int(r["style"] == k["style"]),
                     "musicality": int(r["musicality"]), "repetitive": int(r["repetitive"] or 0),
                     "quiet_fraction": quiet_fraction(k["source_file"])})
        stats = tokens.get((TOKEN_KINDS[k["condition"]], k["track_id"]), {})
        rows[-1].update({key: float(stats[key]) if stats else "" for key in ("usage_l0", "repeat_l0")})
        rows[-1]["note"] = r["note"]
    out = os.path.join(args.key_dir, f"ratings_{args.listener}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"listener": args.listener, "rated": len(rows), "of": len(key), "chance_style_accuracy": 1 / len(styles),
               "conditions": {}}
    for condition in CONDITIONS:
        group = [r for r in rows if r["condition"] == condition]
        if not group:
            continue
        correct = sum(r["style_correct"] for r in group)
        summary["conditions"][condition] = {
            "clips": len(group),
            "judged_real": float(np.mean([r["judged_real"] for r in group])),
            "style_accuracy": correct / len(group),
            # one-sided: better than guessing among the styles
            "style_accuracy_p": float(binomtest(correct, len(group), 1 / len(styles), alternative="greater").pvalue),
            "musicality": float(np.mean([r["musicality"] for r in group])),
            "musicality_std": float(np.std([r["musicality"] for r in group], ddof=1)) if len(group) > 1 else 0.0,
            "repetitive": float(np.mean([r["repetitive"] for r in group])),
            "quiet_fraction": float(np.mean([r["quiet_fraction"] for r in group])),
            "style_guesses": dict(collections.Counter(r["style_guess"] for r in group).most_common()),
        }
    real = [r for r in rows if r["condition"] == "gercek"]
    generated = [r for r in rows if r["condition"] != "gercek"]
    hits = sum(r["judged_real"] for r in real) + sum(1 - r["judged_real"] for r in generated)
    summary["real_vs_generated_accuracy"] = hits / len(rows)
    summary["real_vs_generated_p"] = float(binomtest(hits, len(rows), 0.5, alternative="greater").pvalue)
    # exploratory, generated clips only: what the musicality rating goes with
    measures = ["quiet_fraction"] + (["usage_l0", "repeat_l0"] if tokens else [])
    summary["generated_musicality_spearman"] = {
        m: dict(zip(("rho", "p"), map(float, spearmanr([r["musicality"] for r in generated], [r[m] for r in generated]))))
        for m in measures}
    summary["generated_musicality_spearman"]["n"] = len(generated)
    with open(os.path.join(args.key_dir, f"summary_{args.listener}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"{args.listener}: {len(rows)}/{len(key)} rated; real-vs-generated accuracy "
          f"{summary['real_vs_generated_accuracy']:.2f} (0.5 = cannot tell)")
    for condition, s in summary["conditions"].items():
        print(f"{condition:9s} n={s['clips']:2d} judged_real={s['judged_real']:.2f} style_acc={s['style_accuracy']:.2f} "
              f"(p={s['style_accuracy_p']:.3f}) musicality={s['musicality']:.2f}±{s['musicality_std']:.2f} "
              f"repetitive={s['repetitive']:.2f} quiet={s['quiet_fraction']:.3f}")
    for m, v in summary["generated_musicality_spearman"].items():
        if m != "n":
            print(f"generated musicality vs {m}: rho={v['rho']:.2f} p={v['p']:.3f}")


if __name__ == "__main__":
    main()
