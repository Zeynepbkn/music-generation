"""Assign tracks to train, validation and test with artist groups and matching style ratios.

Artists are placed largest first into the split that most needs their styles. Many shuffled
runs are scored on per-style track and hour ratios, and the closest assignment is kept.

Once data/manifests/sealed/ exists (src/data/frozen_splits.py) no search is run: sealed tracks keep their
validation/test split, every other kept track goes to train, new tracks of sealed artists are excluded, and the
manifest is written only if it still matches the seal (including the style mix of train).
"""
import argparse
import collections
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frozen_splits import group_of, load_seal, problems  # noqa: E402


def load_rows(path, report_path, cfg):
    with open(report_path, encoding="utf-8", newline="") as f:
        report = {r["track_id"]: r for r in csv.DictReader(f)}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    for r in rows:
        rep = report.get(r["track_id"])
        if r["exclude_reason"] or not rep:
            continue
        if rep["status"] != "ok":
            r["exclude_reason"] = f"preprocess_{rep['status']}"
        elif 1 - float(rep["clean_s"]) / float(rep["raw_s"]) > cfg["max_trim_ratio"]:
            r["exclude_reason"] = "excessive_trimming"
    return fields, rows, report


def build_features(rows, report, cfg):
    """Return artist names, a track and hour matrix per artist, and per-dimension weights."""
    styles = sorted({r["style"] for r in rows})
    mixes = sorted({r["mix"] for r in rows if r["mix"]})
    index = {f"s:{s}": i for i, s in enumerate(styles)}
    index |= {f"h:{s}": i + len(styles) for i, s in enumerate(styles)}
    index |= {f"m:{m}": i + 2 * len(styles) for i, m in enumerate(mixes)}
    weights = np.r_[np.ones(len(styles)), np.full(len(styles), cfg["hours_weight"]), np.full(len(mixes), cfg["mix_weight"])]
    artists = collections.defaultdict(lambda: np.zeros(len(index)))
    for r in rows:
        group = cfg["artist_groups"].get(r["artist"], r["artist"])
        v = artists[group]
        v[index[f"s:{r['style']}"]] += 1
        v[index[f"h:{r['style']}"]] += float(report[r["track_id"]]["clean_s"]) / 3600
        if r["mix"]:
            v[index[f"m:{r['mix']}"]] += 1
    return list(artists), np.stack(list(artists.values())), weights


def max_artist_share(matrix, choice, split, n_styles):
    """Sum, over styles, of the largest single-artist share of that style within a split."""
    rows = matrix[choice == split][:, :n_styles]
    style_totals = rows.sum(axis=0)
    return float((rows.max(axis=0) / np.maximum(style_totals, 1)).sum())


def assign(matrix, ratios, rng, noise, pinned, ascending):
    """Place artists greedily; pinned artists are fixed to the first split (train) beforehand."""
    totals = matrix.sum(axis=0)
    targets = np.outer(ratios, totals)
    assigned = np.zeros((len(ratios), matrix.shape[1]))
    assigned[0] = matrix[pinned].sum(axis=0)
    free = np.setdiff1d(np.arange(len(matrix)), pinned)
    sizes = matrix[free].sum(axis=1) * rng.uniform(1 - noise, 1 + noise, len(free))
    order = free[np.argsort(sizes if ascending else -sizes)]
    choice = np.zeros(len(matrix), dtype=int)
    for a in order:
        need = (targets - assigned) / np.maximum(targets, 1e-9)
        score = (need * matrix[a]).sum(axis=1)
        choice[a] = int(np.argmax(score))
        assigned[choice[a]] += matrix[a]
    return choice, assigned


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--config", default="configs/data.yaml")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        full = yaml.safe_load(f)
    cfg, audio = full["split"], full["audio"]
    fields, rows, report = load_rows(args.manifest, audio["report"], cfg)
    splits = list(cfg["ratios"])
    loaded = load_seal(args.manifest)
    if loaded:
        assign_sealed(rows, *loaded)
        found = problems(args.manifest, rows)
        if found:
            raise SystemExit(f"not written: the new manifest would break the seal ({len(found)} problems):\n  "
                             + "\n  ".join(found[:20]))
    else:
        search_split(rows, report, cfg, splits)
    write_outputs(args.manifest, fields, rows, report, cfg, splits)


def assign_sealed(rows, meta, sealed):
    """Sealed tracks keep their split; new tracks go to train unless their artist is in a sealed split."""
    sealed_split = {tid: s for s, group in sealed.items() for tid in group}
    sealed_artists = {r["artist_group"] for group in sealed.values() for r in group.values()}
    moved = collections.Counter()
    for r in rows:
        if r["track_id"] in sealed_split:
            r["split"] = sealed_split[r["track_id"]] if not r["exclude_reason"] else ""
        elif r["exclude_reason"]:
            r["split"] = ""
        elif group_of(r, meta["artist_groups"]) in sealed_artists:
            r["split"], r["exclude_reason"] = "", "artist_in_sealed_split"
            moved["excluded (sealed artist)"] += 1
        else:
            r["split"] = "train"
            moved["train"] += 1
    print(f"sealed splits kept; other tracks: {dict(moved)}")


def search_split(rows, report, cfg, splits):
    kept = [r for r in rows if not r["exclude_reason"]]
    names, matrix, weights = build_features(kept, report, cfg)
    ratios = np.array([cfg["ratios"][s] for s in splits])
    totals = matrix.sum(axis=0)
    rng = np.random.default_rng(cfg["seed"])
    pinned = np.array([names.index(a) for a in cfg["pin_to_train"]])
    best, best_loss = None, np.inf
    n_styles = len({r["style"] for r in kept})

    def score(choice):
        assigned = np.stack([matrix[choice == s].sum(axis=0) for s in range(len(splits))])
        share = assigned / np.maximum(totals, 1e-9)
        return (float((np.abs(share - ratios[:, None]) * weights).sum())
                + cfg["diversity_weight"] * sum(max_artist_share(matrix, choice, s, n_styles) for s in (1, 2)))

    for trial in range(cfg["trials"]):
        choice, _ = assign(matrix, ratios, rng, 0.3 if trial else 0.0, pinned, trial % 2 == 1)
        loss = score(choice)
        if loss < best_loss:
            best, best_loss = choice.copy(), loss

    movable = np.setdiff1d(np.arange(len(matrix)), pinned)
    for _ in range(cfg["local_search_steps"]):
        artist, target = int(rng.choice(movable)), int(rng.integers(len(splits)))
        previous = best[artist]
        if target == previous:
            continue
        best[artist] = target
        loss = score(best)
        if loss < best_loss:
            best_loss = loss
        else:
            best[artist] = previous
    print(f"artists={len(names)} tracks={len(kept)} loss={best_loss:.3f}")

    by_artist = {n: splits[best[i]] for i, n in enumerate(names)}
    for r in rows:
        group = cfg["artist_groups"].get(r["artist"], r["artist"])
        r["split"] = by_artist[group] if not r["exclude_reason"] else ""


def write_outputs(manifest, fields, rows, report, cfg, splits):
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    table = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        if r["split"]:
            h = float(report[r["track_id"]]["clean_s"]) / 3600
            for key in (f"style:{r['style']}", *([f"mix:{r['mix']}"] if r["mix"] else []), "total"):
                table[key][f"{r['split']}_tracks"] += 1
                table[key][f"{r['split']}_hours"] += h
    columns = [f"{s}_{k}" for s in splits for k in ("tracks", "hours")]
    with open(cfg["report"], "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group"] + columns)
        for key in sorted(table):
            w.writerow([key] + [round(table[key][c], 2) for c in columns])
    for key in sorted(table):
        t = table[key]
        n = sum(t[f"{s}_tracks"] for s in splits)
        h = sum(t[f"{s}_hours"] for s in splits)
        print(f"{key:30s} " + "  ".join(f"{t[f'{s}_tracks']:4d} ({t[f'{s}_tracks'] / n:5.1%}) {t[f'{s}_hours']:5.1f}h ({t[f'{s}_hours'] / h:5.1%})" for s in splits))


if __name__ == "__main__":
    main()
