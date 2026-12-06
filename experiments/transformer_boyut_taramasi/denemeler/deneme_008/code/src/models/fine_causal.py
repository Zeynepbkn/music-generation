"""Stage 2, second design: levels 1-3 generated left to right (as in today's Transformer), while seeing ALL of level 0.

Why this design (experiments/asama2_ince_seviye_modeli): the fine levels are predicted mostly by finding the same moment
earlier in the track and copying it (teshis/), which a left-to-right decoder learns quickly (transformer_style10), while
the bidirectional masked model learned it slowly and missed its step-10,000 checkpoint. Here:
  encoder  bidirectional (RoPE + a 5-frame depthwise conv) over level 0 of the window: past AND future of the melody
  decoder  causal over levels 1-3 in the MusicGen delay pattern (delays 0, 1, 2), like transformer_style10; at the input
           column whose target is level-1 frame f, the encoder output for frame f is added.
So every fine token is chosen knowing where level 0 goes next, and copying from the track's own past works as before.
"""
import math

import torch
import torch.nn as nn

from src.models.transformer import Block, init_weights, undelay


class FineCausal(nn.Module):
    def __init__(self, cfg, n_tags):
        super().__init__()
        dim, self.size, self.window = cfg["dim"], cfg["codebook_size"], cfg["window"]
        self.levels = cfg["levels"] - 1  # generated levels: 1..3
        self.pad, self.bos = self.size, self.size + 1
        self.coarse = nn.Embedding(self.size + 1, dim)  # + pad past the track end
        kernel = cfg.get("input_conv", 5)
        self.conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.encoder = nn.ModuleList(Block(dim, cfg["heads"], cfg["ff_mult"], cfg["dropout"], causal=False, rope=True)
                                     for _ in range(cfg["encoder_layers"]))
        self.enc_norm = nn.LayerNorm(dim)
        self.codes = nn.ModuleList(nn.Embedding(self.size + 2, dim) for _ in range(self.levels))
        self.tags = nn.Embedding(n_tags + 1, dim)
        self.position = nn.Embedding(self.window, dim)
        self.drop = nn.Dropout(cfg["dropout"])
        self.decoder = nn.ModuleList(Block(dim, cfg["heads"], cfg["ff_mult"], cfg["dropout"])
                                     for _ in range(cfg["decoder_layers"]))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, self.levels * self.size)
        self.apply(init_weights)

    def encode(self, coarse):
        """coarse (B, W) level-0 tokens (pad past the end) -> (B, W, dim)."""
        x = self.coarse(coarse)
        x = self.drop(x + self.conv(x.transpose(1, 2)).transpose(1, 2))
        for block in self.encoder:
            x = block(x)
        return self.enc_norm(x)

    def forward(self, seq, enc, tags):
        """seq (B, 3, L) delayed levels 1-3, enc (B, >=L, dim) aligned so that enc[:, i] is the level-0 frame whose
        level-1 token is predicted after column i -> logits (B, 3, L, size)."""
        b, q, n = seq.shape
        x = sum(emb(seq[:, i]) for i, emb in enumerate(self.codes)) + self.position(torch.arange(n, device=seq.device))
        x = self.drop(torch.cat([self.tags(tags), x + enc[:, :n]], dim=1))
        for block in self.decoder:
            x = block(x)
        out = self.head(self.norm(x[:, tags.shape[1]:]))
        return out.view(b, n, q, self.size).permute(0, 2, 1, 3)


def coarse_window(level0, start, length, pad):
    """level0 (..., T) -> frames [start, start + length), pad past the end."""
    out = torch.full((*level0.shape[:-1], length), pad, dtype=level0.dtype, device=level0.device)
    part = level0[..., start:start + length]
    out[..., :part.shape[-1]] = part
    return out


@torch.no_grad()
def generate_fine(model, coarse, tags, cfg_scale, temperature, top_k, generator, progress=None):
    """coarse (B, T) level 0 -> (B, 4, T): level 0 as given, levels 1-3 sampled column by column (context slides past
    the window as in training; the encoder sees level 0 of the current window, past and future)."""
    b, frames = coarse.shape
    q, device = model.levels, coarse.device
    stream = torch.full((b, q, frames + q), model.pad, dtype=torch.long, device=device)
    stream[:, :, 0] = model.bos
    level = torch.arange(q, device=device)
    both_tags = torch.cat([tags, torch.zeros_like(tags)])
    enc, enc_lo = None, -1
    for col in range(1, frames + q):
        lo = max(0, col - model.window)
        if lo != enc_lo:  # level 0 of the window that starts at column lo (input i <-> frame lo + i)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc = model.encode(coarse_window(coarse, lo, model.window, model.pad))
            enc_lo = lo
        context = stream[:, :, lo:col]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if cfg_scale == 1:
                logits = model(context, enc, tags)[:, :, -1].float()
            else:
                cond, uncond = model(torch.cat([context, context]), torch.cat([enc, enc]), both_tags)[:, :, -1].float().chunk(2)
                logits = uncond + cfg_scale * (cond - uncond)
        logits = logits / temperature
        if top_k:
            logits = logits.masked_fill(logits < logits.topk(top_k, dim=-1).values[..., -1:], -math.inf)
        codes = torch.multinomial(logits.softmax(dim=-1).flatten(0, 1), 1, generator=generator).view(b, q)
        frame = col - 1 - level
        stream[:, :, col] = torch.where((frame >= 0) & (frame < frames), codes, torch.full_like(codes, model.pad))
        if progress and col % 500 == 0:
            progress(col, frames + q - 1)
    return torch.cat([coarse[:, None], undelay(stream, frames)], dim=1)
