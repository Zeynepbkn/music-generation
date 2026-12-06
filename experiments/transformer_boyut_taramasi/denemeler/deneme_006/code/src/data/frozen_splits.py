"""Sealed validation and test splits: new data may only ever go to train.

`seal` writes data/manifests/sealed/ once: the validation and test tracks with their artists and the SHA-256 of their
source audio, cached mel and VQ-VAE tokens, plus the hash of the mel statistics every model was trained with. It
refuses to overwrite an existing seal.

`check` compares a manifest with the seal; load_split() runs the same check every time a split is read, so a training
or evaluation run stops before it uses a changed validation or test set. A manifest breaks the seal when
  - a sealed track is missing, excluded, or in another split,
  - a track that is not sealed is in validation or test,
  - a train track belongs to an artist of the sealed splits (artist leakage),
  - the style mix of train drifts from the sealed splits: each style's share of train tracks and of train hours must
    stay within style_tolerance of its share in validation + test, so new data has to be added in proportion.
`check --deep` also re-hashes the sealed files and the mel statistics.

split_dataset.py reads the seal too: sealed tracks keep their split, every new track goes to train, and new tracks of
sealed artists are excluded.

Run: python src/data/frozen_splits.py seal | check [--deep]"""
import argparse
import csv
import datetime
import functools
import hashlib
import json
import os
import sys

import yaml

SPLITS = ("validation", "test")
# absolute share points; at sealing train was within 0.6 (tracks) and 1.3 (hours) points of validation + test
STYLE_TOLERANCE = {"tracks": 0.02, "hours": 0.03}
FIELDS = ["track_id", "style", "artist", "artist_group", "duration", "path", "audio_sha256", "mel_sha256",
          "token_sha256"]


def seal_dir(manifest):
    return os.path.join(os.path.dirname(os.path.abspath(manifest)), "sealed")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(manifest):
    with open(manifest, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_seal(manifest):
    """-> (meta, {split: {track_id: row}}) or None when the manifest has no seal."""
    folder = seal_dir(manifest)
    if not os.path.exists(os.path.join(folder, "seal.json")):
        return None
    with open(os.path.join(folder, "seal.json"), encoding="utf-8") as f:
        meta = json.load(f)
    sealed = {}
    for split in SPLITS:
        path = os.path.join(folder, f"{split}.csv")
        if sha256(path) != meta["files"][f"{split}.csv"]:
            raise SystemExit(f"seal broken: {path} was edited after sealing")
        with open(path, encoding="utf-8", newline="") as f:
            sealed[split] = {r["track_id"]: r for r in csv.DictReader(f)}
    return meta, sealed


def group_of(row, groups):
    return groups.get(row["artist"], row["artist"])


def style_shares(rows):
    """{style: {"tracks": share of tracks, "hours": share of hours}}"""
    tracks, seconds = {}, {}
    for r in rows:
        tracks[r["style"]] = tracks.get(r["style"], 0) + 1
        seconds[r["style"]] = seconds.get(r["style"], 0.0) + float(r["duration"] or 0)
    n, total = sum(tracks.values()), sum(seconds.values())
    return {s: {"tracks": tracks[s] / n, "hours": seconds[s] / total} for s in sorted(tracks)}


def problems(manifest, rows=None, deep=False):
    """Every way the manifest (or the given rows) departs from the seal; empty when it matches."""
    loaded = load_seal(manifest)
    if loaded is None:
        return []
    meta, sealed = loaded
    rows = read_rows(manifest) if rows is None else rows
    groups = meta["artist_groups"]
    sealed_split = {tid: s for s in SPLITS for tid in sealed[s]}
    sealed_artists = {r["artist_group"] for s in SPLITS for r in sealed[s].values()}
    found, out = set(), []
    for r in rows:
        tid, split = r["track_id"], r["split"]
        if tid in sealed_split:
            found.add(tid)
            if split != sealed_split[tid] or r["exclude_reason"]:
                out.append(f"{tid}: sealed in {sealed_split[tid]}, manifest has split={split!r} "
                           f"exclude_reason={r['exclude_reason']!r}")
        elif split in SPLITS:
            out.append(f"{tid}: not sealed but in {split}")
        elif split == "train" and group_of(r, groups) in sealed_artists:
            out.append(f"{tid}: train track of sealed artist {r['artist']!r}")
    out += [f"{tid}: sealed in {s} but missing from the manifest" for tid, s in sealed_split.items() if tid not in found]
    train = [r for r in rows if r["split"] == "train" and not r["exclude_reason"]]
    if train:
        reference, tolerance, current = meta["style_reference"], meta["style_tolerance"], style_shares(train)
        for style in sorted(set(reference) | set(current)):
            for unit in ("tracks", "hours"):
                want, have = reference.get(style, {}).get(unit, 0.0), current.get(style, {}).get(unit, 0.0)
                if abs(have - want) > tolerance[unit]:
                    out.append(f"style {style}: {have:.1%} of train {unit}, sealed splits have {want:.1%} "
                               f"(allowed ±{tolerance[unit]:.0%}); add new data in proportion to the styles")
    if deep:
        for s in SPLITS:
            for r in sealed[s].values():
                for column, path in (("audio_sha256", r["path"]),
                                     ("mel_sha256", os.path.join(meta["mel_dir"], f"{r['track_id']}.npy")),
                                     ("token_sha256", os.path.join(meta["token_dir"], f"{r['track_id']}.npy"))):
                    if not r[column]:  # not made when sealed (test tokens)
                        continue
                    if not os.path.exists(path):
                        out.append(f"{r['track_id']}: {path} is missing")
                    elif sha256(path) != r[column]:
                        out.append(f"{r['track_id']}: {path} changed after sealing")
        if sha256(meta["stats_path"]) != meta["stats_sha256"]:
            out.append(f"{meta['stats_path']} changed after sealing; every model was trained with the sealed statistics")
    return out


@functools.lru_cache(maxsize=None)
def _checked(manifest, mtime):
    found = problems(manifest)
    if found:
        raise SystemExit(f"{manifest} breaks the sealed validation/test splits ({len(found)} problems):\n  "
                         + "\n  ".join(found[:10]) + "\nSee data/manifests/sealed/README.md.")
    return True


def assert_sealed(manifest):
    """Stop the run if the manifest breaks the seal; checked once per manifest version."""
    _checked(os.path.abspath(manifest), os.path.getmtime(manifest))


def seal(manifest, data_cfg, token_dir, note):
    folder = seal_dir(manifest)
    if os.path.exists(os.path.join(folder, "seal.json")):
        raise SystemExit(f"{folder} already holds a seal; it is never overwritten")
    with open(data_cfg, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mel_dir, stats_path = cfg["audio"]["mel_dir"], cfg["split"]["stats_path"]
    groups = cfg["split"]["artist_groups"]
    rows = read_rows(manifest)
    os.makedirs(folder, exist_ok=True)
    meta = {"sealed_on": datetime.date.today().isoformat(), "manifest": manifest.replace("\\", "/"), "note": note,
            "mel_dir": mel_dir, "token_dir": token_dir, "stats_path": stats_path, "stats_sha256": sha256(stats_path),
            "artist_groups": groups, "splits": {}, "files": {},
            "style_reference": style_shares([r for r in rows if r["split"] in SPLITS]),
            "style_tolerance": STYLE_TOLERANCE}
    for split in SPLITS:
        chosen = sorted((r for r in rows if r["split"] == split), key=lambda r: r["track_id"])
        out = []
        for r in chosen:
            out.append({"track_id": r["track_id"], "style": r["style"], "artist": r["artist"],
                        "artist_group": group_of(r, groups), "duration": r["duration"], "path": r["path"],
                        "audio_sha256": sha256(r["path"]),
                        "mel_sha256": sha256(os.path.join(mel_dir, f"{r['track_id']}.npy")),
                        # test tokens are only exported for the final evaluation, so they may not exist yet
                        "token_sha256": (sha256(token) if os.path.exists(
                            token := os.path.join(token_dir, f"{r['track_id']}.npy")) else "")})
        path = os.path.join(folder, f"{split}.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(out)
        meta["files"][f"{split}.csv"] = sha256(path)
        meta["splits"][split] = {"tracks": len(out), "artists": len({r["artist_group"] for r in out}),
                                 "hours": round(sum(float(r["duration"] or 0) for r in out) / 3600, 1)}
        print(f"{split}: {meta['splits'][split]}")
    with open(os.path.join(folder, "seal.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"sealed -> {folder}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["seal", "check"])
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--token-dir", default="data/cache/tokens/vqvae_rvq4_x4_main")
    p.add_argument("--note", default="")
    p.add_argument("--deep", action="store_true", help="also re-hash the sealed audio, mel, token and stats files")
    args = p.parse_args()
    if args.command == "seal":
        seal(args.manifest, args.config, args.token_dir, args.note)
        return
    found = problems(args.manifest, deep=args.deep)
    if load_seal(args.manifest) is None:
        raise SystemExit("no seal found")
    print("\n".join(found) if found else f"{args.manifest} matches the seal" + (" (files re-hashed)" if args.deep else ""))
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
