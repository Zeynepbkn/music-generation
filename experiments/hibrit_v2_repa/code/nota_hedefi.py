"""hibrit_v2_repa step 1: MIDI-REPA targets. Every train and validation track -> Basic Pitch note posteriorgram
(88 keys, MIDI 21-108, the packaged ICASSP 2022 ONNX model, CPU; the labeler the user checked in
experiments/basic_pitch_secilen36) averaged into the ACE latent frames (25 fps, frame i = [i/25, (i+1)/25) s of the
whole track, as gizil_cikar.py) and stored as uint8 (round(255 * p)) with exactly as many frames as the latent.
Writes data/cache/basic_pitch_roll_25fps/<split>/<track_id>.npy; resumable, atomic writes. Test is never read.
    python -X utf8 experiments/hibrit_v2_repa/kod/nota_hedefi.py --shard 0 --shards 4"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import LATENT_FPS, LATENTS, MANIFEST, ROLLS, ROOT, Log  # noqa: E402

sys.path.insert(0, ROOT)


def pool(note, frames):
    from basic_pitch.constants import ANNOTATIONS_FPS
    edges = np.floor(np.arange(frames + 1) * ANNOTATIONS_FPS / LATENT_FPS).astype(int)
    edges = np.clip(edges, 0, len(note))
    out = np.zeros((frames, note.shape[1]), np.float32)
    for i in range(frames):
        a, b = edges[i], max(edges[i + 1], edges[i] + 1)
        if a < len(note):
            out[i] = note[a:min(b, len(note))].mean(0)
    return np.round(np.clip(out, 0, 1) * 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    from src.data.basic_pitch_backend import load_labeler
    from basic_pitch.inference import run_inference
    labeler = load_labeler()
    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in ("train", "validation") and not r["exclude_reason"]]
    rows = sorted(rows, key=lambda r: r["track_id"])[args.shard::args.shards]
    todo = [r for r in rows if not os.path.exists(os.path.join(ROLLS, r["split"], r["track_id"] + ".npy"))]
    log(f"nota_hedefi: shard {args.shard}/{args.shards}: {len(rows)} tracks, {len(todo)} to do")
    start, audio_s = time.time(), 0.0
    for n, r in enumerate(todo, start=1):
        frames = len(np.load(os.path.join(LATENTS, r["split"], r["track_id"] + ".npy"), mmap_mode="r"))
        note = run_inference(r["path"], labeler)["note"]
        if not np.isfinite(note).all():
            raise SystemExit(f"{r['track_id']}: non-finite posteriorgram")
        roll = pool(note, frames)
        os.makedirs(os.path.join(ROLLS, r["split"]), exist_ok=True)
        target = os.path.join(ROLLS, r["split"], r["track_id"] + ".npy")
        np.save(target + ".tmp.npy", roll)
        os.replace(target + ".tmp.npy", target)
        audio_s += frames / LATENT_FPS
        if n % 200 == 0 or n == len(todo):
            el = time.time() - start
            log(f"nota_hedefi: shard {args.shard}: {n}/{len(todo)}, {audio_s / 3600:.1f} h audio in {el / 3600:.2f} h, "
                f"ETA {(len(todo) - n) * el / n / 3600:.2f} h")


if __name__ == "__main__":
    main()
