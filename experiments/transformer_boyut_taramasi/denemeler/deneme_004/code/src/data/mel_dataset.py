"""Mel segment dataset and balanced sampling weights shared by the training scripts."""
import collections
import csv
import os

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from src.data.frozen_splits import assert_sealed
except ImportError:  # run from inside src/data
    from frozen_splits import assert_sealed


def load_split(manifest, split):
    """Rows of one split; stops the run first if the manifest breaks the sealed validation/test splits."""
    assert_sealed(manifest)
    with open(manifest, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def subsample_by_style(rows, fraction, seed):
    """The same fraction of every style's tracks, drawn with a fixed seed: less data with the same style mix.
    Used for learning-curve runs (data.train_fraction); validation is never subsampled."""
    rng = np.random.default_rng(seed)
    kept = []
    for style in sorted({r["style"] for r in rows}):
        group = sorted((r for r in rows if r["style"] == style), key=lambda r: r["track_id"])
        chosen = rng.choice(len(group), size=max(1, round(len(group) * fraction)), replace=False)
        kept += [group[i] for i in sorted(chosen)]
    return kept


def track_weights(rows, style_power, artist_power):
    """Down-weight large styles and, within a style, artists with many tracks."""
    styles = collections.Counter(r["style"] for r in rows)
    artists = collections.Counter((r["style"], r["artist"]) for r in rows)
    return torch.tensor([styles[r["style"]] ** -style_power * artists[(r["style"], r["artist"])] ** -artist_power
                         for r in rows], dtype=torch.double)


class MelSegments(Dataset):
    """Fixed-length mel crops: random for training, centred for evaluation."""

    def __init__(self, rows, cfg, random_crop):
        self.paths = [os.path.join(cfg["mel_dir"], f"{r['track_id']}.npy") for r in rows]
        self.frames = cfg["segment_frames"]
        self.random_crop = random_crop
        stats = np.load(cfg["stats_path"])
        self.mean, self.std = float(stats["mean"]), float(stats["std"])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        mel = np.load(self.paths[index], mmap_mode="r")
        spare = mel.shape[1] - self.frames
        start = int(torch.randint(0, spare + 1, ()).item()) if self.random_crop else spare // 2
        segment = np.array(mel[:, start:start + self.frames], dtype=np.float32)
        return torch.from_numpy((segment - self.mean) / self.std)


class TokenMelSegments(Dataset):
    """Band-normalised mel crops paired with the VQ-VAE tokens of the same frames."""

    def __init__(self, rows, cfg, random_crop):
        self.ids = [r["track_id"] for r in rows]
        self.mel_dir, self.token_dir = cfg["mel_dir"], cfg["token_dir"]
        self.frames, self.stride = cfg["segment_frames"], cfg["token_stride"]
        self.random_crop = random_crop
        self.levels = cfg.get("levels")  # only the first `levels` RVQ levels reach the renderer; None = all
        stats = np.load(cfg["stats_path"])
        self.band_mean = stats["band_mean"].astype(np.float32)[:, None]
        self.band_std = stats["band_std"].astype(np.float32)[:, None]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        mel = np.load(os.path.join(self.mel_dir, f"{self.ids[index]}.npy"), mmap_mode="r")
        tokens = np.load(os.path.join(self.token_dir, f"{self.ids[index]}.npy"), mmap_mode="r")
        spare = tokens.shape[1] - self.frames // self.stride
        first = int(torch.randint(0, spare + 1, ()).item()) if self.random_crop else spare // 2
        start = first * self.stride
        segment = np.array(mel[:, start:start + self.frames], dtype=np.float32)
        codes = np.array(tokens[:self.levels, first:first + self.frames // self.stride], dtype=np.int64)
        return torch.from_numpy((segment - self.band_mean) / self.band_std), torch.from_numpy(codes)
