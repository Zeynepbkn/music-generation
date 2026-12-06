"""Mark tracks in tracks.csv as excluded according to listening ratings and group filters.

Files stay on disk. Existing exclude reasons are kept, and tracks rated ok are never filtered.
"""
import argparse
import collections
import csv

import yaml


def reason_for(row, rating, cfg, calm):
    if rating == "ok":
        return ""
    if rating:
        return "listening_vocal" if rating == "vocal" else "listening_rejected"
    tags = set(row["tags"].split("|"))
    calm_only = row["mix"] in cfg["calm_only_mixes"] if row["mix"] else row["style"] in cfg["calm_only_styles"]
    if calm_only and not tags & calm:
        return "not_calm_tagged"
    if tags & {f"genre:{g}" for g in cfg["mix_excluded_genres"].get(row["mix"], [])}:
        return "mix_genre_filter"
    return ""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ratings", default="data/manifests/listening_ratings.csv")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--config", default="configs/data.yaml")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        full = yaml.safe_load(f)
    cfg, calm = full["listening"], {f"mood:{m}" for m in full["jamendo"]["calm_moods"]}
    with open(args.ratings, encoding="utf-8-sig", newline="") as f:
        ratings = {r["track_id"]: r["rating"] for r in csv.DictReader(f)}
    with open(args.manifest, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)

    for r in rows:
        if not r["exclude_reason"]:
            r["exclude_reason"] = reason_for(r, ratings.get(r["track_id"], ""), cfg, calm)

    with open(args.manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(collections.Counter(r["exclude_reason"] or "kept" for r in rows))
    kept = [r for r in rows if not r["exclude_reason"]]
    print(f"kept={len(kept)} hours={sum(float(r['duration']) for r in kept) / 3600:.1f}")
    for key in ("style", "mix"):
        groups = collections.defaultdict(list)
        for r in kept:
            if r[key]:
                groups[r[key]].append(r)
        for name, v in sorted(groups.items()):
            print(f"{key}={name}: {len(v)} tracks {sum(float(r['duration']) for r in v) / 3600:.1f}h "
                  f"artists={len({r['artist'] for r in v})}")


if __name__ == "__main__":
    main()
