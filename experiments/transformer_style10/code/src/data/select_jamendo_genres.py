"""Select calm, instrumental MTG-Jamendo tracks per genre for the m-a-p/MTG mirror.

Each track goes to exactly one genre, artists are capped per genre, and calm-tagged
tracks are preferred before neutral ones. Tracks already on disk win ties in each tier.
"""
import argparse
import collections
import csv
import json
import os
import random
import time
import urllib.request

import yaml

TREE_URL = "https://huggingface.co/api/datasets/{repo}/tree/main/audio/{folder:02d}"


def load_tracks(path):
    tracks = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            tags = collections.defaultdict(set)
            for t in p[5:]:
                cat, val = t.split("---")
                tags[cat].add(val)
            tracks.append({"track_id": p[0], "artist": p[1], "tsv_path": p[3], "duration": float(p[4]), "tags": tags})
    return tracks


def get_json(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.load(r), r.headers.get("Link") or ""
        except OSError:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def mirror_sizes(repo):
    sizes = {}
    for folder in range(100):
        url = TREE_URL.format(repo=repo, folder=folder)
        while url:
            entries, link = get_json(url)
            sizes.update({e["path"]: e["size"] for e in entries if e.get("type") == "file"})
            url = link[1:link.index(">")] if 'rel="next"' in link else None
    return sizes


def hf_path(track):
    return f"audio/{track['tsv_path'].rsplit('.', 1)[0]}.low.flac"


def tier(track, cfg):
    """0 for calm-tagged, 1 for neutral, None when the track must be excluded."""
    tags = track["tags"]
    if (tags["mood/theme"] & set(cfg["excluded_moods"]) or tags["genre"] & set(cfg["excluded_genres"])
            or tags["instrument"] & set(cfg["excluded_instruments"])):
        return None
    return 0 if tags["mood/theme"] & set(cfg["calm_moods"]) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tsv", required=True)
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--out-dir", default="data/raw/jamendo")
    p.add_argument("--output", default="data/manifests/jamendo_genres_selection.csv")
    p.add_argument("--extra", action="store_true", help="append extra_genres, keeping the existing selection")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["jamendo"]
    sizes = mirror_sizes(cfg["repo"])
    genres = set(cfg["genres"])
    rng = random.Random(cfg["seed"])

    todo = cfg["genres"]
    if args.extra:
        with open(args.output, encoding="utf-8", newline="") as f:
            done = {r["style"] for r in csv.DictReader(f)}
        todo = [g for g in cfg["extra_genres"] if g not in done]
        genres |= set(cfg["extra_genres"])

    selected = []
    for genre in todo:
        pool = []
        for t in load_tracks(args.tsv):
            level = tier(t, cfg)
            if (t["tags"]["genre"] & genres == {genre} and t["duration"] >= cfg["min_duration_s"]
                    and level is not None and hf_path(t) in sizes):
                on_disk = os.path.exists(os.path.join(args.out_dir, *hf_path(t).split("/")[1:]))
                pool.append((level, not on_disk, rng.random(), t))
        pool.sort(key=lambda x: x[:3])

        seen, taken = collections.Counter(), []
        for level, _, _, t in pool:
            if len(taken) == cfg["tracks_per_genre"]:
                break
            if seen[t["artist"]] < cfg["max_tracks_per_artist"]:
                seen[t["artist"]] += 1
                taken.append((level, t))
        selected += [{"hf_path": hf_path(t), "track_id": t["track_id"], "artist": t["artist"], "tsv_path": t["tsv_path"],
                      "duration": t["duration"], "style": genre, "tier": level, "size": sizes[hf_path(t)]}
                     for level, t in taken]
        print(f"{genre}: pool={len(pool)} calm_pool={sum(x[0] == 0 for x in pool)} taken={len(taken)} "
              f"calm_taken={sum(lv == 0 for lv, _ in taken)} artists={len(seen)} "
              f"hours={sum(t['duration'] for _, t in taken) / 3600:.1f} "
              f"GB={sum(sizes[hf_path(t)] for _, t in taken) / 1e9:.2f}", flush=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "a" if args.extra else "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0]))
        if not args.extra:
            w.writeheader()
        w.writerows(selected)
    print(f"total={len(selected)} GB={sum(s['size'] for s in selected) / 1e9:.2f} "
          f"artists_in_multiple_genres={sum(n > 1 for n in collections.Counter((a for a, _ in {(s['artist'], s['style']) for s in selected})).values())}")


if __name__ == "__main__":
    main()
