"""Build data/manifests/tracks.csv from the Jamendo selections and the hand-collected lo-fi folder."""
import argparse
import collections
import csv
import hashlib
import os
import re

import yaml

from select_jamendo_genres import load_tracks

FIELDS = ["track_id", "source", "path", "license", "style", "mix", "tags", "artist", "split", "duration",
          "exclude_reason"]
BITRATES = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
RATES = [44100, 48000, 32000]
TITLE_MOOD = re.compile(r"\(\s*lo-?\s?fi\s*,\s*([^)]+?)\s*\)", re.I)


def read_licenses(path):
    """Map 'NN/id.mp3' entries of audio_licenses.txt to their licence URL."""
    licenses, current = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if re.fullmatch(r"\d{2}/\d+\.mp3", line):
                current = line
            elif current and line.startswith("Available under"):
                licenses[current] = line.rsplit(": ", 1)[-1]
                current = None
    return licenses


def id3_size(data):
    if data[:3] != b"ID3":
        return 0
    return 10 + ((data[6] & 127) << 21 | (data[7] & 127) << 14 | (data[8] & 127) << 7 | (data[9] & 127))


def mp3_duration(data, start):
    pos, seconds = start, 0.0
    while pos + 4 < len(data):
        h = int.from_bytes(data[pos:pos + 4], "big")
        b, r = (h >> 12) & 15, (h >> 10) & 3
        if (h >> 21) != 0x7FF or ((h >> 19) & 3) != 3 or ((h >> 17) & 3) != 1 or b in (0, 15) or r == 3:
            pos += 1
            continue
        pos += 144 * BITRATES[b] * 1000 // RATES[r] + ((h >> 9) & 1)
        seconds += 1152 / RATES[r]
    return seconds


def tag_text(tag):
    """Lower-cased text of an ID3 block, readable for both single-byte and UTF-16 frames."""
    return tag.replace(b"\0", b"").decode("latin-1").lower()


def license_from_tag(text):
    found = re.search(r"https?://creativecommons\.org/[a-z/.\d-]+", text)
    return found.group(0) if found else None


def jamendo_rows(args, cfg, licenses, tracks):
    order = cfg["genres"] + cfg["extra_genres"]
    for path, mixed in ((args.genres, False), (args.mixes, True)):
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                t = tracks[r["track_id"]]
                tags = [f"genre:{g}" for g in sorted(t["tags"]["genre"])]
                tags += [f"instrument:{i}" for i in sorted(t["tags"]["instrument"])]
                tags += [f"mood:{m}" for m in sorted(t["tags"]["mood/theme"])]
                style = next((g for g in order if g in t["tags"]["genre"]), "other") if mixed else r["style"]
                folder = "mixed" if mixed else r["style"]
                yield {"track_id": r["track_id"], "source": f"mtg-jamendo ({cfg['repo']})",
                       "path": f"{args.jamendo_dir}/{folder}/{os.path.basename(r['hf_path'])}",
                       "license": licenses.get(r["tsv_path"], "unknown"), "style": style,
                       "mix": r.get("mix", ""), "tags": "|".join(tags), "artist": r["artist"], "split": "",
                       "duration": r["duration"], "exclude_reason": ""}


def lofi_rows(cfg):
    for name in sorted(os.listdir(cfg["dir"])):
        if not name.lower().endswith(".mp3"):
            continue
        path = f"{cfg['dir']}/{name}"
        with open(path, "rb") as f:
            data = f.read()
        start = id3_size(data)
        text = tag_text(data[:start])
        duration = mp3_duration(data, start)
        artist = name.split(" - ")[0].strip()
        moods = TITLE_MOOD.search(name)
        tags = [f"genre:{cfg['style']}"]
        if moods:
            tags += [f"mood:{m.strip().lower()}" for m in moods.group(1).split(",")]
        licence = license_from_tag(text) or ("cc0 (from filename, unverified)"
                                             if name.startswith(cfg["cc0_filename_prefix"]) else "unknown")
        reason = ("ai_generated" if any(m in text for m in cfg["ai_tag_markers"])
                  else "under_min_duration" if duration < cfg["min_duration_s"] else "")
        yield {"track_id": f"lofi_{hashlib.sha1(name.encode('utf-8')).hexdigest()[:10]}", "source": "user_collected",
               "path": path, "license": licence, "style": cfg["style"], "mix": "", "tags": "|".join(tags),
               "artist": cfg["artist_aliases"].get(artist, artist), "split": "", "duration": round(duration, 1),
               "exclude_reason": reason}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tsv", required=True)
    p.add_argument("--licenses", required=True, help="audio_licenses.txt from the MTG-Jamendo repository")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--genres", default="data/manifests/jamendo_genres_selection.csv")
    p.add_argument("--mixes", default="data/manifests/jamendo_mixed_selection.csv")
    p.add_argument("--jamendo-dir", default="data/raw/jamendo")
    p.add_argument("--output", default="data/manifests/tracks.csv")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tracks = {t["track_id"]: t for t in load_tracks(args.tsv)}
    rows = list(jamendo_rows(args, cfg["jamendo"], read_licenses(args.licenses), tracks)) + list(lofi_rows(cfg["lofi"]))

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    missing = [r["path"] for r in rows if not os.path.exists(r["path"])]
    print(f"rows={len(rows)} unique_ids={len({r['track_id'] for r in rows})} missing_files={len(missing)} {missing[:3]}")
    print("exclude:", collections.Counter(r["exclude_reason"] or "kept" for r in rows))
    print("unknown licence:", collections.Counter(r["source"] for r in rows if r["license"].startswith(("unknown", "cc0"))))


if __name__ == "__main__":
    main()
