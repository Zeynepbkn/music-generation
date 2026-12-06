"""Cache cleaned 22.05 kHz audio chunks for vocoder training.

The vocoder learns mel -> waveform, so it needs the same audio the mel cache was made from
(preprocess.load_clean: mono, 22.05 kHz, silence trimmed, loudness normalised). Whole tracks would
take ~26 GB, so each track keeps a few evenly spread chunks instead:
  train      --train-chunks chunks of --chunk-s seconds, positions jittered with a per-track seed
  validation 3 chunks at 25 / 50 / 75 % of the track (fixed, used for the vocoder's validation)
The test split is never touched. Saved as int16 arrays [chunks, samples] in --out-dir/<track_id>.npy.
Resumable: existing files are skipped.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import concurrent.futures as cf
import sys
import zlib

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mel_dataset import load_split  # noqa: E402
from preprocess import load_clean  # noqa: E402


def chunk_starts(total, length, count, split, track_id):
    spare = max(0, total - length)
    if split == "validation":
        return [int(spare * q) for q in (0.25, 0.5, 0.75)]
    rng = np.random.default_rng(zlib.crc32(track_id.encode()))
    edges = np.linspace(0, spare, count + 1)
    return [int(rng.uniform(a, b)) for a, b in zip(edges[:-1], edges[1:])]


def work(row, split, cfg, out_dir, count, length):
    out = os.path.join(out_dir, f"{row['track_id']}.npy")
    if os.path.exists(out):
        return row["track_id"], "exists"
    try:
        clean, _ = load_clean(row["path"], cfg)
        if clean is None:
            return row["track_id"], "too_short"
        if len(clean) < length:
            clean = np.pad(clean, (0, length - len(clean)))
        chunks = np.stack([clean[s:s + length] for s in chunk_starts(len(clean), length, count, split, row["track_id"])])
        tmp = out + ".tmp.npy"
        np.save(tmp, np.round(np.clip(chunks, -1, 1) * 32767).astype(np.int16))
        os.replace(tmp, out)
        return row["track_id"], "ok"
    except Exception as e:  # report and continue
        return row["track_id"], f"failed {type(e).__name__}: {e}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--out-dir", default="data/cache/vocoder_audio")
    p.add_argument("--train-chunks", type=int, default=6)
    p.add_argument("--chunk-s", type=float, default=10.0)
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["audio"]
    os.makedirs(args.out_dir, exist_ok=True)
    length = int(args.chunk_s * cfg["sample_rate"])
    jobs = [(r, s) for s in ("train", "validation") for r in load_split(args.manifest, s)]
    done = 0
    with cf.ProcessPoolExecutor(args.workers or cfg["workers"]) as pool:
        futures = [pool.submit(work, r, s, cfg, args.out_dir, args.train_chunks, length) for r, s in jobs]
        for fut in cf.as_completed(futures):
            track, status = fut.result()
            done += 1
            if status not in ("ok", "exists"):
                print(track, status, flush=True)
            if done % 100 == 0:
                print(f"{done}/{len(jobs)}", flush=True)
    print(f"finished {done}/{len(jobs)}")


if __name__ == "__main__":
    main()
