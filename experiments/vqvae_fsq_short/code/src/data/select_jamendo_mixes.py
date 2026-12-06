"""Select multi-genre MTG-Jamendo tracks that are not already in the per-genre selection.

Mixes are processed in config order and each track is assigned to the first mix it fits.
Mixes without a limit keep every eligible track; limited mixes cap tracks per artist.
"""
import argparse
import collections
import csv
import random

import yaml

from select_jamendo_genres import hf_path, load_tracks, mirror_sizes, tier


def fits(track, mix, calm_moods):
    tags = track["tags"]
    return (set(mix.get("all_genres", [])) <= tags["genre"]
            and (not mix.get("any_genres") or tags["genre"] & set(mix["any_genres"]))
            and (not mix.get("instruments") or tags["instrument"] & set(mix["instruments"]))
            and (not mix.get("calm") or tags["mood/theme"] & calm_moods))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tsv", required=True)
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--existing", default="data/manifests/jamendo_genres_selection.csv")
    p.add_argument("--output", default="data/manifests/jamendo_mixed_selection.csv")
    p.add_argument("--only", nargs="*", help="write only these mixes, in config order")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["jamendo"]
    with open(args.existing, encoding="utf-8", newline="") as f:
        used = {r["track_id"] for r in csv.DictReader(f)}
    sizes = mirror_sizes(cfg["repo"])
    calm_moods = set(cfg["calm_moods"])
    rng = random.Random(cfg["seed"])
    tracks = [t for t in load_tracks(args.tsv)
              if t["duration"] >= cfg["min_duration_s"] and tier(t, cfg) is not None and hf_path(t) in sizes]
    rng.shuffle(tracks)

    selected = []
    for name, mix in cfg["mixes"].items():
        pool = sorted((t for t in tracks if t["track_id"] not in used and fits(t, mix, calm_moods)),
                      key=lambda t: tier(t, cfg))
        seen, taken = collections.Counter(), []
        for t in pool:
            if mix["limit"] is not None and len(taken) == mix["limit"]:
                break
            if mix["limit"] is None or seen[t["artist"]] < cfg["max_tracks_per_artist"]:
                seen[t["artist"]] += 1
                taken.append(t)
        used |= {t["track_id"] for t in taken}
        print(f"{name}: pool={len(pool)} taken={len(taken)} artists={len(seen)} "
              f"top_artist={max(seen.values(), default=0)} hours={sum(t['duration'] for t in taken) / 3600:.1f} "
              f"GB={sum(sizes[hf_path(t)] for t in taken) / 1e9:.2f}", flush=True)
        if args.only is None or name in args.only:
            selected += [{"hf_path": hf_path(t), "track_id": t["track_id"], "artist": t["artist"],
                          "tsv_path": t["tsv_path"], "duration": t["duration"], "style": "mixed", "mix": name,
                          "size": sizes[hf_path(t)]} for t in taken]

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0]))
        w.writeheader()
        w.writerows(selected)
    print(f"written={len(selected)} GB={sum(s['size'] for s in selected) / 1e9:.2f}")


if __name__ == "__main__":
    main()
