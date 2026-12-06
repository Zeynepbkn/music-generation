"""Download the selected FMA tracks out of fma_full.zip (~880 GB) without fetching the whole archive.

The zip's central directory is read over HTTP range requests (about 9 MB), then each selected
member is fetched by its byte range, decompressed and checked against the archive's own SHA-1
list. Resumable: files already on disk with the right SHA-1 are skipped. Afterwards each MP3's
duration is compared with the FMA metadata and the verified files are written to the manifest.
"""
import argparse
import bz2
import concurrent.futures as cf
import csv
import hashlib
import io
import os
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib

import soundfile as sf
import yaml

FIELDS = ["track_id", "source", "path", "license", "style", "artist", "duration", "year", "title", "genres", "tags",
          "size", "sha1"]
USER_AGENT = "music-dataset-research/1.0"


def get_range(url, start, end, retries=6, backoff=10, timeout=120):
    """Bytes [start, end) of url, retried with exponential backoff."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if len(data) != end - start:
                raise IOError(f"short read {len(data)} != {end - start}")
            return data
        except (urllib.error.URLError, OSError) as e:
            error = e
            time.sleep(min(300, backoff * 2 ** attempt))
    raise IOError(f"range {start}-{end}: {error}")


class RemoteFile(io.RawIOBase):
    """Seekable read-only view of a remote file, for zipfile to read the central directory."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        end = min(self.size, self.pos + len(b))
        if end <= self.pos:
            return 0
        data = get_range(self.url, self.pos, end)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def read_member(url, info):
    """Fetch and decompress one zip member by its byte range."""
    header = get_range(url, info.header_offset, info.header_offset + 30)
    signature, *_, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", header)
    if signature != 0x04034B50:
        raise IOError(f"{info.filename}: bad local header")
    start = info.header_offset + 30 + name_len + extra_len
    data = get_range(url, start, start + info.compress_size)
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    if info.compress_type == zipfile.ZIP_BZIP2:
        return bz2.decompress(data)
    raise IOError(f"{info.filename}: unsupported compression {info.compress_type}")


def sha1_file(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def local_path(row, out_dir):
    return os.path.join(out_dir, row["style"], f"{int(row['fma_id']):06d}.mp3")


def fetch(row, infos, sums, args):
    dst = local_path(row, args.out_dir)
    expected = sums[row["zip_path"]]
    if os.path.exists(dst) and sha1_file(dst) == expected:
        return "skipped"
    data = read_member(args.url, infos[row["zip_path"]])
    if hashlib.sha1(data).hexdigest() != expected:
        raise IOError(f"{row['zip_path']}: SHA-1 mismatch")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(f"{dst}.part", "wb") as f:
        f.write(data)
    os.replace(f"{dst}.part", dst)
    return "downloaded"


def check_duration(row, args):
    """Return an error string, or None when the decoded duration matches the metadata (catches truncated files).

    libsndfile is used because FMA has many MPEG-2 (22.05 kHz) files, which the MPEG-1 frame
    counter in build_manifest.py cannot read."""
    try:
        seconds = sf.info(local_path(row, args.out_dir)).duration
    except RuntimeError as e:
        return f"undecodable: {e}"
    short = float(row["duration"]) - seconds  # only a shortfall means a truncated file; FMA metadata is sometimes too short
    return None if short <= args.max_duration_diff else f"truncated: {seconds:.1f}s vs metadata {row['duration']}s"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only the first N selected tracks (for a test run)")
    p.add_argument("--max-duration-diff", type=float, default=3.0)
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["fma"]
    args.url, args.out_dir = cfg["archive_url"], cfg["out_dir"]

    with open(cfg["selection"], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[:args.limit]

    t0 = time.time()
    archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(args.url), buffer_size=1 << 20))
    infos = {i.filename: i for i in archive.infolist()}
    sums = {}
    for line in archive.read("fma_full/checksums").decode().splitlines():
        digest, name = line.split(maxsplit=1)
        sums[f"fma_full/{name}"] = digest
    missing = [r["zip_path"] for r in rows if r["zip_path"] not in infos or r["zip_path"] not in sums]
    total = sum(infos[r["zip_path"]].compress_size for r in rows if r["zip_path"] in infos)
    print(f"archive index read in {time.time() - t0:.0f}s; {len(rows)} tracks, {total / 1e9:.1f} GB to fetch; "
          f"not in archive: {len(missing)}", flush=True)
    rows = [r for r in rows if r["zip_path"] not in missing]

    counts, failures, done_bytes, t0 = {"downloaded": 0, "skipped": 0}, [], 0, time.time()
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, r, infos, sums, args): r for r in rows}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            try:
                counts[fut.result()] += 1
                done_bytes += infos[futures[fut]["zip_path"]].compress_size
            except OSError as e:
                failures.append(str(e))
            if i % 25 == 0 or i == len(rows):
                rate = done_bytes / max(1e-9, time.time() - t0)
                eta = (total - done_bytes) / max(rate, 1) / 60
                print(f"{i}/{len(rows)} {counts} failed={len(failures)} {done_bytes / 1e9:.1f}/{total / 1e9:.1f} GB "
                      f"{rate / 1e6:.1f} MB/s ETA {eta:.0f} min", flush=True)

    ok_rows, bad = [], {}
    for r in rows:
        path = local_path(r, args.out_dir)
        if not os.path.exists(path):
            bad[r["track_id"]] = "missing"
            continue
        error = check_duration(r, args)
        if error:
            bad[r["track_id"]] = error
        else:
            ok_rows.append(r)

    with open(cfg["manifest"], "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in ok_rows:
            path = local_path(r, args.out_dir)
            w.writerow({"track_id": r["track_id"], "source": "fma_full", "path": path.replace(os.sep, "/"),
                        "license": r["license"], "style": r["style"], "artist": r["artist"], "duration": r["duration"],
                        "year": r["year"], "title": r["title"], "genres": r["genres"], "tags": r["tags"],
                        "size": os.path.getsize(path), "sha1": sums[r["zip_path"]]})

    print(f"verified_ok={len(ok_rows)} bad={len(bad)} failed={len(failures)}", flush=True)
    for k, v in list(bad.items())[:20]:
        print(f"BAD {k}: {v}", flush=True)
    for msg in failures[:20]:
        print(f"FAILED {msg}", flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
