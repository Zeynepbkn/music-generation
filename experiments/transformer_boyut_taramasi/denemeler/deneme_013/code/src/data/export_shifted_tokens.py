"""Pitch-shifted copies of the TRAIN tracks as VQ-VAE tokens (experiments/transformer_style10_ton_kaydirma, step 0).

For every train track and every shift k: k semitones at the source sample rate, then the cleaning chain of the cached
mels (pitch_shift.load_clean_shifts) -> log-mel (float16, as cached) -> normalised with the existing mel stats
-> tokens with export_tokens.encode_track -> <out-root>/<token set>_ton<k:+d>/<track_id>.npy. No mel or audio is
written. Validation and test are never read: rows come from load_split(..., "train") only.

CPU workers load and shift; the main process encodes on the GPU. Resumable: tracks whose files all exist are skipped.
Pilot timing: --limit 20. Run: python src/data/export_shifted_tokens.py --tool rubberband
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.export_tokens import encode_track  # noqa: E402
from src.data.mel_dataset import load_split  # noqa: E402
from src.data.pitch_shift import TOOLS, load_clean_shifts, mel_f16  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402

LOG = "experiments/transformer_style10_ton_kaydirma/ton_kaydirma_uretim.log"


def shift_dir(out_root, token_set, k):
    return os.path.join(out_root, f"{token_set}_ton{k:+d}")


def _work(job):
    row, shifts, tool, audio_cfg = job
    start = time.time()
    copies, clean = load_clean_shifts(row["path"], audio_cfg, shifts, tool)
    mels = {k: mel_f16(y, audio_cfg) for k, y in copies.items()}
    return row, mels, len(clean) / audio_cfg["sample_rate"], time.time() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tool", choices=TOOLS, required=True)
    p.add_argument("--shifts", type=int, nargs="+", default=[-3, -2, -1, 1, 2, 3])
    p.add_argument("--checkpoint", default="experiments/vqvae_rvq4_x4_main/checkpoints/best.pt")
    p.add_argument("--token-set", default="vqvae_rvq4_x4_main", help="name of the unshifted token folder")
    p.add_argument("--out-root", default="data/cache/tokens")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--limit", type=int, help="only the first N pending tracks (pilot timing)")
    args = p.parse_args()
    if 0 in args.shifts:
        p.error("shift 0 is the original token set")

    with open("configs/data.yaml", encoding="utf-8") as f:
        audio_cfg = yaml.safe_load(f)["audio"]
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = VQVAE(cfg["model"]).to(device).eval()
    model.load_state_dict(state["model"])
    stats = np.load(cfg["data"]["stats_path"])
    mean, std = float(stats["mean"]), float(stats["std"])
    window, down = cfg["data"]["segment_frames"], 2 ** len(cfg["model"]["channels"])
    for k in args.shifts:
        os.makedirs(shift_dir(args.out_root, args.token_set, k), exist_ok=True)

    rows = load_split(cfg["data"]["manifest"], "train")
    assert all(r["split"] == "train" for r in rows)
    pending = [r for r in rows if not all(os.path.exists(os.path.join(shift_dir(args.out_root, args.token_set, k),
                                                                      f"{r['track_id']}.npy")) for k in args.shifts)]
    if args.limit:
        pending = pending[:args.limit]

    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    log = open(LOG, "a", encoding="utf-8")

    def say(text):
        print(text, flush=True)
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        log.flush()

    say(f"start tool={args.tool} shifts={args.shifts} train={len(rows)} pending={len(pending)} workers={args.workers} "
        f"checkpoint={args.checkpoint}")
    t0, audio_s, done = time.time(), 0.0, 0
    jobs = [(r, args.shifts, args.tool, audio_cfg) for r in pending]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for row, mels, seconds, _ in pool.imap_unordered(_work, jobs):
            original = np.load(os.path.join(cfg["data"]["mel_dir"], f"{row['track_id']}.npy"), mmap_mode="r")
            for k, mel in mels.items():
                if mel.shape != original.shape:
                    raise RuntimeError(f"{row['track_id']} ton{k:+d}: mel {mel.shape} != cached {original.shape}")
                tokens = encode_track(model, (mel - mean) / std, window, down, args.batch, device)
                path = os.path.join(shift_dir(args.out_root, args.token_set, k), f"{row['track_id']}.npy")
                np.save(path + ".tmp.npy", tokens)
                os.replace(path + ".tmp.npy", path)
            done += 1
            audio_s += seconds * len(mels)
            if done % 20 == 0 or done == len(pending):
                elapsed = time.time() - t0
                rate = audio_s / elapsed
                left = sum(float(r["duration"]) for r in pending[done:]) * len(args.shifts) if done < len(pending) else 0
                say(f"{done}/{len(pending)} tracks | {audio_s / 3600:.1f} h shifted audio | {rate:.0f}x realtime | "
                    f"ETA ~{left / max(rate, 1e-9) / 3600:.1f} h")
    say(f"done {done} tracks in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
