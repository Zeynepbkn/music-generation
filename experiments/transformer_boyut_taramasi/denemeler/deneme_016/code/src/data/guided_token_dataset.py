"""Original acoustic tokens paired with frame-aligned waveform chroma; no pitch augmentation."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.chroma_guides import guide_window
from src.data.token_dataset import FRAME_RATE, delayed_window, track_tags


class GuidedTokenSequences(Dataset):
    def __init__(self, rows, cfg, vocab, levels, size, window, guide_dir, train):
        if cfg.get('pitch_shift'):
            raise ValueError('pilot requires original tokens and guides; pitch augmentation must be absent')
        self.rows, self.cfg, self.levels, self.size = rows, cfg, levels, size
        self.window, self.guide_dir, self.train = window, Path(guide_dir), train
        self.vocab = {t: i+1 for i, t in enumerate(vocab)}
        for row in rows:
            if not (self.guide_dir / f"{row['track_id']}.npy").exists():
                raise FileNotFoundError(f"Missing chroma for {row['track_id']}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        tokens = np.load(Path(self.cfg['token_dir']) / f"{row['track_id']}.npy", mmap_mode='r')
        guide = np.load(self.guide_dir / f"{row['track_id']}.npy", mmap_mode='r')
        if guide.shape != (tokens.shape[1], 13):
            raise ValueError(f"unaligned guide: {row['track_id']}")
        last = tokens.shape[1] + self.levels - 1 - self.window
        if last < 0:
            raise ValueError(f"short track: {row['track_id']}")
        if self.train:
            draw = torch.rand(()).item()
            edge = self.cfg['edge_crop_prob']
            start = 0 if draw < edge else last if draw < 2*edge else int(torch.randint(last+1, ()).item())
        else:
            start = last//2
        seq = delayed_window(tokens, start, self.window+1, self.size, self.size+1)
        memory, valid = guide_window(guide, start, self.window, self.levels)
        tags = [self.vocab[t] for t in track_tags(row, 'style') if t in self.vocab]
        if self.train and torch.rand(()).item() < self.cfg['null_condition_prob']:
            tags = []
        padded = np.zeros(self.cfg['max_tags'], dtype=np.int64)
        padded[:len(tags)] = tags
        seconds = np.array([max(0, start-1)/FRAME_RATE, tokens.shape[1]/FRAME_RATE], dtype=np.float32)
        return tuple(torch.from_numpy(x) for x in (seq, padded, seconds, memory, valid))
