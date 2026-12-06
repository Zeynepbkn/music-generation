"""Token windows in the MusicGen delay pattern, with tag and timing conditions, for training the Transformer."""
import collections
import os

import numpy as np
import torch
from torch.utils.data import Dataset

FRAME_RATE = 22050 / 256 / 4


def track_tags(row, condition="tags"):
    """A track's conditioning: all of its metadata tags, or only its style as genre:<style> when condition is "style"."""
    if condition == "style":
        return [f"genre:{row['style']}"]
    return [t for t in row["tags"].split("|") if t]


def build_tag_vocab(rows, min_count, condition="tags"):
    """Tags seen in at least min_count training tracks; index 0 is reserved for the empty tag."""
    counts = collections.Counter(t for r in rows for t in track_tags(r, condition))
    return sorted(t for t, n in counts.items() if n >= min_count)


def delayed_window(tokens, start, length, pad, bos):
    """Columns [start, start + length) of the BOS-prefixed delay stream: column j holds frame j - 1 - k at level k."""
    levels, frames = tokens.shape
    column = np.arange(start, start + length)
    frame = column[None, :] - 1 - np.arange(levels)[:, None]
    lo = max(0, start - levels)
    chunk = np.array(tokens[:, lo:min(frames, start + length)], dtype=np.int64)
    level, col = np.nonzero((frame >= 0) & (frame < frames))
    out = np.full((levels, length), pad, dtype=np.int64)
    out[level, col] = chunk[level, frame[level, col] - lo]
    out[:, column == 0] = bos
    return out


class TokenSequences(Dataset):
    """Random windows for training (with tag dropout), or the start, middle and end window of each track for evaluation."""

    def __init__(self, rows, cfg, vocab, levels, codebook_size, window, train):
        self.ids = [r["track_id"] for r in rows]
        index = {t: i + 1 for i, t in enumerate(vocab)}
        self.tags = [[index[t] for t in track_tags(r, cfg.get("condition", "tags")) if t in index] for r in rows]
        self.token_dir, self.window, self.train = cfg["token_dir"], window, train
        self.levels, self.pad, self.bos = levels, codebook_size, codebook_size + 1
        self.max_tags, self.edge_prob = cfg["max_tags"], cfg["edge_crop_prob"]
        self.tag_drop, self.null_prob = cfg["tag_drop_prob"], cfg["null_condition_prob"]

    def __len__(self):
        return len(self.ids) if self.train else 3 * len(self.ids)

    def __getitem__(self, index):
        track = index if self.train else index // 3
        tokens = np.load(os.path.join(self.token_dir, f"{self.ids[track]}.npy"), mmap_mode="r")
        last = tokens.shape[1] + self.levels - 1 - self.window
        if self.train:
            draw = torch.rand(()).item()
            start = 0 if draw < self.edge_prob else last if draw < 2 * self.edge_prob else int(torch.randint(0, last + 1, ()).item())
        else:
            start = (0, last // 2, last)[index % 3]
        seq = delayed_window(tokens, start, self.window + 1, self.pad, self.bos)

        tags = list(self.tags[track])
        if self.train:
            if torch.rand(()).item() < self.null_prob:
                tags = []
            else:
                tags = [t for t in tags if torch.rand(()).item() >= self.tag_drop]
            tags = [tags[i] for i in torch.randperm(len(tags)).tolist()]
        padded = np.zeros(self.max_tags, dtype=np.int64)
        padded[:min(len(tags), self.max_tags)] = tags[:self.max_tags]
        seconds = np.array([max(0, start - 1) / FRAME_RATE, tokens.shape[1] / FRAME_RATE], dtype=np.float32)
        return torch.from_numpy(seq), torch.from_numpy(padded), torch.from_numpy(seconds)
