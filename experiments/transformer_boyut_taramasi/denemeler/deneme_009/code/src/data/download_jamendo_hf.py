"""Download selected full-length MTG-Jamendo tracks from the m-a-p/MTG Hugging Face mirror.

Resumable: finished files with the expected size are skipped. After downloading, every
file's FLAC header is checked and its duration compared with the Jamendo metadata.
"""
import argparse
import concurrent.futures as cf
import csv
import os
import time
import urllib.error
import urllib.request

BASE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def mirror_path(row, out_dir):
    return os.path.join(out_dir, *row["hf_path"].split("/")[1:])


def local_path(row, out_dir):
    return os.path.join(out_dir, row["style"], os.path.basename(row["hf_path"]))


def fetch(row, args):
    dst = local_path(row, args.out_dir)
    size = int(row["size"])
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return "skipped"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    old = mirror_path(row, args.out_dir)
    if os.path.exists(old) and os.path.getsize(old) == size:
        os.replace(old, dst)
        return "moved"
    part = f"{dst}.part"
    url = BASE_URL.format(repo=args.repo, path=row["hf_path"])
    for attempt in range(args.retries):
        try:
            with urllib.request.urlopen(url, timeout=args.timeout) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if os.path.getsize(part) != size:
                raise IOError(f"size mismatch: {os.path.getsize(part)} != {size}")
            os.replace(part, dst)
            return "downloaded"
        except (urllib.error.URLError, OSError) as e:
            error = e
            time.sleep(min(300, args.backoff * 2 ** attempt))
    if os.path.exists(part):
        os.remove(part)
    raise IOError(f"{row['hf_path']}: {error}")


def check_file(row, args):
    """Return an error string, or None when the file matches the metadata."""
    path = local_path(row, args.out_dir)
    if not os.path.exists(path) or os.path.getsize(path) != int(row["size"]):
        return "missing or wrong size"
    with open(path, "rb") as f:
        head = f.read(42)
    if head[:4] != b"fLaC":
        return "not a FLAC file"
    info = int.from_bytes(head[18:26], "big")
    rate, samples = info >> 44, info & ((1 << 36) - 1)
    if not rate:
        return "invalid sample rate"
    diff = abs(samples / rate - float(row["duration"]))
    return f"duration differs by {diff:.2f}s" if diff > args.max_duration_diff else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", required=True, help="CSV with hf_path, duration, style, size columns")
    p.add_argument("--out-dir", default="data/raw/jamendo")
    p.add_argument("--manifest", default="data/manifests/jamendo_genres.csv")
    p.add_argument("--repo", default="m-a-p/MTG")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--retries", type=int, default=6)
    p.add_argument("--backoff", type=float, default=10)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--max-duration-diff", type=float, default=1.0)
    args = p.parse_args()

    with open(args.selection, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    counts, failures = {"downloaded": 0, "moved": 0, "skipped": 0}, []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for i, fut in enumerate(cf.as_completed(pool.submit(fetch, r, args) for r in rows), 1):
            try:
                counts[fut.result()] += 1
            except OSError as e:
                failures.append(str(e))
            if i % 100 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} {counts} failed={len(failures)}", flush=True)

    errors = {r["hf_path"]: check_file(r, args) for r in rows}
    bad = {k: v for k, v in errors.items() if v}
    os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["track_id", "source", "path", "style", "artist", "duration", "size"])
        w.writeheader()
        for r in rows:
            if r["hf_path"] not in bad:
                w.writerow({"track_id": r["track_id"], "source": f"mtg-jamendo ({args.repo})",
                            "path": local_path(r, args.out_dir).replace(os.sep, "/"), "style": r["style"],
                            "artist": r["artist"], "duration": r["duration"], "size": r["size"]})

    print(f"verified_ok={len(rows) - len(bad)} bad={len(bad)}", flush=True)
    for k, v in list(bad.items())[:20]:
        print(f"BAD {k}: {v}", flush=True)
    for msg in failures[:20]:
        print(f"FAILED {msg}", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
