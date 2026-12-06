"""Compare the melody measures of two Transformer diagnostics runs on the same validation prompts.

Both runs use the same prompts (transformer_diagnostics.py picks them from the validation split the same way), so each
generated clip of run A has a partner in run B; the paired Wilcoxon test is taken over those pairs. The real-token clips
are shared and give the target values. Writes a JSON summary to --out."""
import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import wilcoxon

MEASURES = ("pitch_change", "chroma_clarity", "quiet_fraction")


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["kind"], r["track_id"]): {**r, **{m: float(r[m]) for m in MEASURES}} for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", required=True, help="audio.csv of the first run")
    p.add_argument("--b", required=True, help="audio.csv of the second run")
    p.add_argument("--names", nargs=2, default=["a", "b"])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    a, b = load(args.a), load(args.b)
    na, nb = args.names
    summary = {"a": {"name": na, "file": args.a}, "b": {"name": nb, "file": args.b}, "kinds": {}}
    for kind in ("real", "conditional", "unconditional"):
        keys = sorted(k for k in a if k[0] == kind and k in b)
        if not keys:
            continue
        entry = {"pairs": len(keys)}
        for m in MEASURES:
            x, y = np.array([a[k][m] for k in keys]), np.array([b[k][m] for k in keys])
            p_value = float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
            entry[m] = {na: float(x.mean()), nb: float(y.mean()), "diff": float((y - x).mean()),
                        f"{nb}_higher": int((y > x).sum()), "p": p_value}
        summary["kinds"][kind] = entry
        print(f"{kind} ({len(keys)} pairs)")
        for m in MEASURES:
            e = entry[m]
            print(f"  {m:<15} {na}={e[na]:.3f}  {nb}={e[nb]:.3f}  diff={e['diff']:+.3f}  "
                  f"{nb} higher {e[f'{nb}_higher']}/{len(keys)}  p={e['p']:.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
