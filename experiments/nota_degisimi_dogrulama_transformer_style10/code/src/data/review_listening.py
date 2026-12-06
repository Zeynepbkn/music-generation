"""Summarise listening ratings per group and apply the keep, tighten or drop thresholds."""
import argparse
import collections
import csv

KEEP_AT, TIGHTEN_AT = 0.7, 0.5


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ratings", required=True)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    args = p.parse_args()

    with open(args.ratings, encoding="utf-8-sig", newline="") as f:
        ratings = list(csv.DictReader(f))
    with open(args.manifest, encoding="utf-8", newline="") as f:
        tracks = {r["track_id"]: r for r in csv.DictReader(f)}

    groups = collections.defaultdict(collections.Counter)
    for r in ratings:
        groups[r["group"]][r["rating"] or "empty"] += 1
    print(f"rows={len(ratings)} rated={sum(bool(r['rating']) for r in ratings)}")
    for group, c in groups.items():
        rated = sum(n for k, n in c.items() if k != "empty")
        share = c["ok"] / rated if rated else 0
        verdict = "keep" if share >= KEEP_AT else "tighten" if share >= TIGHTEN_AT else "drop"
        print(f"{group}: ok={c['ok']} no={c['no']} vocal={c['vocal']} empty={c['empty']} verdict={verdict}")

    print("\nnotes:")
    for r in ratings:
        if r["note"].strip():
            print(f"{r['id']} [{r['rating']}] {r['note']}")
    print("\nrejected:")
    for r in ratings:
        if r["rating"] in ("no", "vocal"):
            t = tracks[r["track_id"]]
            print(f"{r['id']} {r['rating']} {t['artist']} :: {t['tags']}")


if __name__ == "__main__":
    main()
