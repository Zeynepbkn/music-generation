"""Put the tracks a listener rated "ok" into data/manifests/tracks.csv as new, unsplit rows.

Works for any extra source with a downloads CSV (track_id, path, style, artist, duration, and
optionally license, tags) and listening-round ratings (src/data/make_listening_set.py pages):
  FMA:              --downloads data/manifests/fma_downloads.csv
                    --ratings "experiments/veri_kontrolleri/fma_dinleme/puanlar*.csv" --source fma_full
  Jamendo neutral:  --downloads data/manifests/jamendo_neutral_downloads.csv
                    --ratings "experiments/veri_kontrolleri/jamendo_notr_dinleme/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), neutral"
Only "ok" tracks are added. Rerunnable: rows of this downloads CSV are replaced, so a later round just adds
its picks. Then run preprocess.py, split_dataset.py (new tracks -> train, checked against the seal) and
export_tokens.py --splits train.
"""
import argparse
import collections
import csv
import glob


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--downloads", required=True)
    p.add_argument("--ratings", required=True, help="glob of ratings CSVs")
    p.add_argument("--source", required=True)
    args = p.parse_args()

    ratings = {}
    for path in sorted(glob.glob(args.ratings)):
        with open(path, encoding="utf-8-sig", newline="") as f:
            ratings |= {r["track_id"]: r["rating"] for r in csv.DictReader(f) if r["rating"]}
    with open(args.downloads, encoding="utf-8", newline="") as f:
        downloads = list(csv.DictReader(f))
    ours = {r["track_id"] for r in downloads}
    accepted = [r for r in downloads if ratings.get(r["track_id"]) == "ok"]
    with open(args.manifest, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, [r for r in reader if r["track_id"] not in ours]
    clash = [r["track_id"] for r in accepted if r["track_id"] in {x["track_id"] for x in rows}]
    if clash:
        raise SystemExit(f"track ids already in the manifest from another source: {clash[:5]}")

    def conditioning_tags(r):
        """Jamendo-style 'category:value' tags; anything else (FMA's free-text tags) falls back to the style."""
        tags = [t for t in (r.get("tags") or "").split("|") if t]
        return "|".join(tags) if tags and all(":" in t for t in tags) else f"genre:{r['style']}"

    for r in accepted:
        rows.append({"track_id": r["track_id"], "source": args.source, "path": r["path"],
                     "license": r.get("license") or "see source", "style": r["style"], "mix": "",
                     "tags": conditioning_tags(r), "artist": r["artist"], "split": "",
                     "duration": r["duration"], "exclude_reason": ""})
    with open(args.manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"ratings={len(ratings)} ({dict(collections.Counter(ratings.values()))}); added {len(accepted)} tracks, "
          f"{sum(float(r['duration']) for r in accepted) / 3600:.1f} h: {dict(collections.Counter(r['style'] for r in accepted))}")


if __name__ == "__main__":
    main()
