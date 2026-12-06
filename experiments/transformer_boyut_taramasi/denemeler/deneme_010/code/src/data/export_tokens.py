"""Encode whole tracks into VQ-VAE tokens with overlapping windows, matching the crop length used in training."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402


def window_starts(frames, window, hop):
    """Window starts covering the track; the last one is aligned to the final whole token."""
    last = frames - window
    return sorted({*range(0, last, hop), last})


@torch.no_grad()
def encode_track(model, mel, window, down, batch, device):
    """Keep the centre of each window, where the encoder sees context on both sides."""
    usable = mel.shape[1] // down * down
    starts = window_starts(usable, window, window // 2)
    margin = window // down // 4
    tokens = None
    for i in range(0, len(starts), batch):
        chunk = np.stack([mel[:, s:s + window] for s in starts[i:i + batch]])
        codes = model.encode(torch.from_numpy(chunk).to(device)).cpu().numpy()
        if tokens is None:
            tokens = np.zeros((codes.shape[1], usable // down), dtype=np.uint16)
        for start, code in zip(starts[i:i + batch], codes):
            first = start // down
            keep_from = 0 if start == 0 else margin
            keep_to = code.shape[1] if start == starts[-1] else code.shape[1] - margin
            tokens[:, first + keep_from:first + keep_to] = code[:, keep_from:keep_to]
    return tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="experiments/vqvae_rvq4_x4_main/checkpoints/best.pt")
    p.add_argument("--out-dir", default="data/cache/tokens/vqvae_rvq4_x4_main")
    p.add_argument("--splits", nargs="+", default=["train", "validation"])
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()

    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = VQVAE(cfg["model"]).to(device).eval()
    model.load_state_dict(state["model"])
    stats = np.load(cfg["data"]["stats_path"])
    mean, std = float(stats["mean"]), float(stats["std"])
    window, down = cfg["data"]["segment_frames"], 2 ** len(cfg["model"]["channels"])
    os.makedirs(args.out_dir, exist_ok=True)

    for split in args.splits:
        rows = load_split(cfg["data"]["manifest"], split)
        for i, row in enumerate(rows):
            path = os.path.join(args.out_dir, f"{row['track_id']}.npy")
            if os.path.exists(path):
                continue
            mel = (np.load(os.path.join(cfg["data"]["mel_dir"], f"{row['track_id']}.npy")).astype(np.float32) - mean) / std
            np.save(path, encode_track(model, mel, window, down, args.batch, device))
            if (i + 1) % 200 == 0:
                print(f"{split}: {i + 1}/{len(rows)}", flush=True)
        print(f"{split}: done {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
