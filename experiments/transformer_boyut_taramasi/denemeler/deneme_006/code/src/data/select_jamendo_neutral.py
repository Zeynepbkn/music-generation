"""Sample MTG-Jamendo "neutral" tracks (no calm tag, no excluded tag) for a listening round.

Same rules as the first Jamendo selection (one genre among ours, >= 60 s, no excluded mood,
genre or voice tag, artists capped per style counting the tracks already in the manifest),
but only tracks that are not in tracks.csv yet and whose artist is not in a sealed split.
`--n` tracks are spread evenly over the styles, artists drawn round-robin. The output works
with download_jamendo_hf.py and, after listening, add_listened_tracks.py.
"""
import argparse
import collections
import csv
import random

import yaml

from select_jamendo_genres import hf_path, load_tracks, mirror_sizes, tier


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tsv", default="data/raw/mtg_jamendo_meta/raw_30s_cleantags_50artists.tsv")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--sealed-dir", default="data/manifests/sealed")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--quota", default="", help="per-style counts such as classical=22,jazz=14 (overrides the even split of --n)")
    p.add_argument("--require-genre", help="only tracks that also carry this Jamendo genre tag, e.g. ethno")
    p.add_argument("--require-instrument", help="only tracks that carry this Jamendo instrument tag, e.g. ukulele")
    p.add_argument("--as-other", action="store_true",
                   help="with --require-genre/--require-instrument: also take matching tracks that carry none of our genres, as style 'other'")
    p.add_argument("--tiers", default="1", help="comma-separated tiers to take: 1 = neutral, 0 = calm-tagged")
    p.add_argument("--per-artist", type=int, default=1, help="tracks per artist per style in this selection")
    p.add_argument("--exclude", nargs="*", default=[], help="earlier selection CSVs whose tracks were already heard")
    p.add_argument("--output", default="data/manifests/jamendo_neutral_selection.csv")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["jamendo"]
    with open(args.manifest, encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    in_manifest = {r["track_id"] for r in manifest}
    for path in args.exclude:
        with open(path, encoding="utf-8") as f:
            in_manifest |= {r["track_id"] for r in csv.DictReader(f)}
    used = collections.Counter((r["style"], r["artist"]) for r in manifest if not r["exclude_reason"])
    sealed = set()
    for split in ("validation", "test"):
        with open(f"{args.sealed_dir}/{split}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sealed |= {r["artist"], r["artist_group"]}

    tiers = {int(x) for x in args.tiers.split(",")}
    sizes = mirror_sizes(cfg["repo"])
    main_genres, extra = cfg["genres"], cfg["extra_genres"]
    pools = collections.defaultdict(list)
    for t in load_tracks(args.tsv):
        for genre in main_genres + extra:
            genres = set(main_genres) | (set(extra) if genre in extra else set())
            if (t["tags"]["genre"] & genres == {genre} and t["duration"] >= cfg["min_duration_s"] and tier(t, cfg) in tiers
                    and (not args.require_genre or args.require_genre in t["tags"]["genre"])
                    and (not args.require_instrument or args.require_instrument in t["tags"]["instrument"])
                    and t["track_id"] not in in_manifest and t["artist"] not in sealed and hf_path(t) in sizes):
                pools[genre].append(t)
        wanted = ((not args.require_genre or args.require_genre in t["tags"]["genre"])
                  and (not args.require_instrument or args.require_instrument in t["tags"]["instrument"]))
        if (args.as_other and wanted and not t["tags"]["genre"] & set(main_genres + extra)
                and t["duration"] >= cfg["min_duration_s"] and tier(t, cfg) in tiers and t["track_id"] not in in_manifest
                and t["artist"] not in sealed and hf_path(t) in sizes):
            pools["other"].append(t)

    rng = random.Random(args.seed)
    styles = sorted(pools)
    quota = {s: args.n // len(styles) + (i < args.n % len(styles)) for i, s in enumerate(styles)}
    if args.quota:
        quota = {s: 0 for s in styles} | {k: int(v) for k, v in (x.split("=") for x in args.quota.split(","))}
    selected = []
    for style in styles:
        by_artist = collections.defaultdict(list)
        for t in pools[style]:
            if used[(style, t["artist"])] < cfg["max_tracks_per_artist"]:
                by_artist[t["artist"]].append(t)
        artists = sorted(by_artist)
        rng.shuffle(artists)
        for a in artists:
            rng.shuffle(by_artist[a])
        # artists round-robin, up to --per-artist each: maximal variety
        taken = [by_artist[a][k] for k in range(args.per_artist) for a in artists if k < len(by_artist[a])][:quota[style]]
        for t in taken:
            tags = ([f"genre:{g}" for g in sorted(t["tags"]["genre"])] + [f"instrument:{i}" for i in sorted(t["tags"]["instrument"])]
                    + [f"mood:{m}" for m in sorted(t["tags"]["mood/theme"])])
            selected.append({"hf_path": hf_path(t), "track_id": t["track_id"], "artist": t["artist"],
                             "tsv_path": t["tsv_path"], "duration": t["duration"], "style": style, "tier": tier(t, cfg),
                             "size": sizes[hf_path(t)], "tags": "|".join(tags)})
        print(f"{style}: pool={len(pools[style])} artists={len(by_artist)} taken={len(taken)}", flush=True)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0]))
        w.writeheader()
        w.writerows(selected)
    print(f"total={len(selected)} hours={sum(s['duration'] for s in selected) / 3600:.1f} "
          f"GB={sum(s['size'] for s in selected) / 1e9:.2f}")


if __name__ == "__main__":
    main()
