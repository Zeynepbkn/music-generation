"""Select Free Music Archive (fma_full) tracks for our styles, as extra train-only data.

A track must map to exactly one style through its FMA genres, have no excluded genre,
last 60 s to 20 min, date from min_year or later, and not belong to an artist of the
sealed validation/test splits. Artists are capped per style and drawn round-robin, so
no artist dominates. The number kept per style is what the seal's style tolerance lets
into train, times `oversample`, to leave room for listening screening.
"""
import argparse
import ast
import collections
import csv
import json
import math
import random

import pandas as pd
import yaml

FIELDS = ["track_id", "fma_id", "zip_path", "style", "artist", "duration", "year", "year_source", "title",
          "genres", "license", "tags"]


def norm(name):
    return " ".join(str(name).lower().split())


def track_year(row):
    """Album release year, else recording year, else upload year."""
    for column, source in ((("album", "date_released"), "album_released"), (("track", "date_recorded"), "recorded"),
                           (("track", "date_created"), "uploaded")):
        date = pd.to_datetime(row[column], errors="coerce")
        if pd.notna(date):
            return date.year, source
    return None, "none"


def candidates(cfg, sealed_artists):
    tracks = pd.read_csv(f"{cfg['metadata_dir']}/tracks.csv", index_col=0, header=[0, 1], low_memory=False)
    genres = pd.read_csv(f"{cfg['metadata_dir']}/genres.csv", index_col=0)
    top = {i: genres.loc[genres.loc[i, "top_level"], "title"] for i in genres.index}
    names = genres["title"].to_dict()
    style_of = {g: s for s, ids in cfg["styles"].items() for g in ids}
    excluded, excluded_top = set(cfg["excluded_genres"]), set(cfg["excluded_top_genres"])

    pools, reasons = collections.defaultdict(list), collections.Counter()
    for fma_id, r in tracks.iterrows():
        ids = set(ast.literal_eval(r[("track", "genres_all")]))
        styles = {style_of[g] for g in ids if g in style_of}
        if not styles:
            continue
        year, source = track_year(r)
        artist = norm(r[("artist", "name")])
        reason = ("excluded_genre" if ids & excluded or {top[g] for g in ids} & excluded_top
                  else "multi_style" if len(styles) > 1
                  else "duration" if not cfg["min_duration_s"] <= r[("track", "duration")] <= cfg["max_duration_s"]
                  else "too_old" if year is None or year < cfg["min_year"]
                  else "sealed_artist" if artist in sealed_artists else "")
        reasons[reason or "candidate"] += 1
        if reason:
            continue
        tags = ast.literal_eval(r[("track", "tags")]) + ast.literal_eval(r[("album", "tags")])
        style = styles.pop()
        pools[style].append({
            "track_id": f"fma_{fma_id:06d}", "fma_id": fma_id, "zip_path": f"fma_full/{fma_id // 1000:03d}/{fma_id:06d}.mp3",
            "style": style, "artist": r[("artist", "name")], "duration": r[("track", "duration")], "year": year,
            "year_source": source, "title": r[("track", "title")], "genres": "|".join(names[g] for g in sorted(ids)),
            "license": r[("track", "license")], "tags": "|".join(sorted({norm(t) for t in tags}))})
    return pools, reasons


def artist_round_robin(rows, cap, rng):
    """Shuffle, then take one track per artist per round, at most `cap` per artist."""
    by_artist = collections.defaultdict(list)
    for r in rows:
        by_artist[norm(r["artist"])].append(r)
    artists = sorted(by_artist)
    rng.shuffle(artists)
    for a in artists:
        rng.shuffle(by_artist[a])
    ordered = []
    for round_ in range(cap):
        ordered += [by_artist[a][round_] for a in artists if round_ < len(by_artist[a])]
    return ordered


def addable(train, available, reference, tolerance):
    """Most tracks per style that keep every style's track share within the seal's tolerance."""
    def ok(add):
        n = {s: train[s] + add[s] for s in train}
        total = sum(n.values())
        return all(abs(n[s] / total - reference[s]["tracks"]) <= tolerance for s in train)

    add, changed = collections.Counter(), True
    while changed:
        changed = False
        for s in sorted(train, key=lambda s: train[s] + add[s]):
            if add[s] < available.get(s, 0):
                add[s] += 1
                if ok(add):
                    changed = True
                else:
                    add[s] -= 1
    return add


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--sealed-dir", default="data/manifests/sealed")
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["fma"]

    sealed_artists = set()
    for split in ("validation", "test"):
        with open(f"{args.sealed_dir}/{split}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sealed_artists |= {norm(r["artist"]), norm(r["artist_group"])}
    with open(f"{args.sealed_dir}/seal.json", encoding="utf-8") as f:
        seal = json.load(f)
    with open(args.manifest, encoding="utf-8") as f:
        train = collections.Counter(r["style"] for r in csv.DictReader(f) if r["split"] == "train")

    pools, reasons = candidates(cfg, sealed_artists)
    rng = random.Random(cfg["seed"])
    ordered = {s: artist_round_robin(pools[s], cfg["max_tracks_per_artist"], rng) for s in sorted(pools)}
    fits = addable(train, {s: len(v) for s, v in ordered.items()}, seal["style_reference"], seal["style_tolerance"]["tracks"])

    selected = []
    print(f"{'style':<14}{'train':>6}{'pool':>6}{'fits':>6}{'chosen':>7}{'hours':>7}")
    for s in sorted(train):
        take = ordered.get(s, [])[:min(len(ordered.get(s, [])), math.ceil(cfg["oversample"] * fits[s]))]
        selected += take
        print(f"{s:<14}{train[s]:>6}{len(ordered.get(s, [])):>6}{fits[s]:>6}{len(take):>7}"
              f"{sum(r['duration'] for r in take) / 3600:>7.1f}")
    print(f"total {len(selected)} tracks, {sum(r['duration'] for r in selected) / 3600:.1f} h; "
          f"within tolerance {sum(fits.values())}; filter counts {dict(reasons)}")

    with open(cfg["selection"], "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(selected)


if __name__ == "__main__":
    main()
