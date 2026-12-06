"""asama1_seslestirici step 0: time-correct Basic Pitch note rolls on the ACE latent frames (on_kayit §2).

Why: data/cache/basic_pitch_roll_25fps (hibrit_v2_repa/kod/nota_hedefi.py) pooled Basic Pitch frames as if they were
86 per second (basic_pitch.constants.ANNOTATIONS_FPS). run_inference really advances 142 kept frames per window hop
of 36,164 samples at 22,050 Hz (86.58 frames/s on average) and trims its output to duration x 86 frames, so those rolls
drift behind the audio by ~0.7 % of the time (~0.35 s at 50 s; checked against the audio on 3 tracks, 3 Dec 2026)
and miss the last ~0.7 % of every track.
Here: the same packaged ICASSP 2022 ONNX labeler (CPU), with the trim length computed at the true frame rate (the whole
track is covered); raw frame j of window k = j // 142, m = j % 142 starts at (k * 36164 + m * 256) / 22050 s (the
window layout of run_inference: 15 of 30 overlap frames dropped on each side, input padded by 15 frames); every latent
frame i (25/s, [i/25, (i+1)/25) of the whole track, as gizil_cikar.py) is the mean of the raw frames that start in it.
Stored as uint8 (round(255 * p)), exactly as many frames as the latent, in data/cache/basic_pitch_roll_25fps_v2/
<split>/<track_id>.npy (the old rolls stay for hibrit v2's record). Resumable, atomic writes. Test is never read.
    python -X utf8 experiments/iki_asamali_zincir/asama1_seslestirici/kod/nota_rulosu.py --shard 0 --shards 4"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import LATENT_FPS, LATENTS, MANIFEST, ROLLS, ROOT, Log  # noqa: E402

sys.path.insert(0, ROOT)
KEPT, HOP_SAMPLES, FRAME_SAMPLES, RATE = 142, 36164, 256, 22050


def frame_starts(n):
    j = np.arange(n)
    return ((j // KEPT) * HOP_SAMPLES + (j % KEPT) * FRAME_SAMPLES) / RATE


def pool(note, frames):
    idx = np.floor(frame_starts(len(note)) * LATENT_FPS).astype(int)
    out = np.zeros((frames, note.shape[1]), np.float64)
    count = np.zeros(frames)
    ok = idx < frames
    np.add.at(out, idx[ok], note[ok])
    np.add.at(count, idx[ok], 1)
    out[count > 0] /= count[count > 0, None]
    return np.round(np.clip(out, 0, 1) * 255).astype(np.uint8)


def transcribe(path, labeler):
    """run_inference with the output trimmed at the true frame rate, so the whole track is covered."""
    from basic_pitch import inference
    saved = inference.ANNOTATIONS_FPS
    inference.ANNOTATIONS_FPS = KEPT * RATE / HOP_SAMPLES + 1  # trim length only; +1 frame/s margin, extra frames are empty
    try:
        return inference.run_inference(path, labeler)["note"]
    finally:
        inference.ANNOTATIONS_FPS = saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--parcalar", help="code test only: comma-separated validation track ids, written to --cikti")
    p.add_argument("--cikti", default=ROLLS)
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    from src.data.basic_pitch_backend import load_labeler
    labeler = load_labeler()
    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in ("train", "validation") and not r["exclude_reason"]]
    if args.parcalar:
        rows = [r for r in rows if r["track_id"] in args.parcalar.split(",")]
    rows = sorted(rows, key=lambda r: r["track_id"])[args.shard::args.shards]
    todo = [r for r in rows if not os.path.exists(os.path.join(args.cikti, r["split"], r["track_id"] + ".npy"))]
    log(f"nota_rulosu: shard {args.shard}/{args.shards}: {len(rows)} tracks, {len(todo)} to do -> {args.cikti}")
    start, audio_s = time.time(), 0.0
    for n, r in enumerate(todo, start=1):
        frames = len(np.load(os.path.join(LATENTS, r["split"], r["track_id"] + ".npy"), mmap_mode="r"))
        note = transcribe(r["path"], labeler)
        if not np.isfinite(note).all():
            raise SystemExit(f"{r['track_id']}: non-finite posteriorgram")
        covered = frame_starts(len(note))[-1] * LATENT_FPS
        if covered < frames - 2:
            raise SystemExit(f"{r['track_id']}: notes cover {covered:.0f} of {frames} latent frames")
        roll = pool(note, frames)
        os.makedirs(os.path.join(args.cikti, r["split"]), exist_ok=True)
        target = os.path.join(args.cikti, r["split"], r["track_id"] + ".npy")
        np.save(target + ".tmp.npy", roll)
        os.replace(target + ".tmp.npy", target)
        audio_s += frames / LATENT_FPS
        if n % 200 == 0 or n == len(todo):
            el = time.time() - start
            log(f"nota_rulosu: shard {args.shard}: {n}/{len(todo)}, {audio_s / 3600:.1f} h audio in {el / 3600:.2f} h, "
                f"ETA {(len(todo) - n) * el / n / 3600:.2f} h")


if __name__ == "__main__":
    main()
