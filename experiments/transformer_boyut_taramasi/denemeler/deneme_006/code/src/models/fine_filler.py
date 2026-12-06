"""Stage 2 of the coarse-to-fine model: fill RVQ levels 1-3 while seeing the whole of level 0 (SoundStorm / MaskGIT).

Why (experiments/kaba_seviye_testi_transformer_style10): with real level 0 and levels 1-3 sampled by today's
left-to-right Transformer, the melody score fell from 3.60 (real) to 2.75. That model fills fine levels seeing only the
past of level 0. This one is bidirectional: every frame sees level 0 (and the filled lower levels) before and after it.

Training: one target level k in 1..3 per batch. Levels < k are real, levels > k are fully masked, a random share
cos(u * pi / 2) of level k is masked; the loss is on the masked positions of level k only.
Sampling: level by level; each level starts fully masked and is filled in a few steps, the most confident tokens first
(MaskGIT cosine schedule), the rest predicted again with them known.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.transformer import Block, init_weights


class FineFiller(nn.Module):
    def __init__(self, cfg, n_tags):
        super().__init__()
        dim, self.levels, self.size, self.window = cfg["dim"], cfg["levels"], cfg["codebook_size"], cfg["window"]
        self.mask = self.size  # token id of a hidden position
        self.codes = nn.ModuleList(nn.Embedding(self.size + 1, dim) for _ in range(self.levels))
        self.tags = nn.Embedding(n_tags + 1, dim)
        self.target = nn.Embedding(self.levels, dim)  # which level is being filled
        self.position = nn.Embedding(self.window, dim)
        # Local mixing before attention (SoundStorm uses Conformer convolutions): a frame learns its neighbours at once,
        # which the in-track "find the same moment earlier and copy it" lookup needs. RoPE gives relative positions.
        kernel = cfg.get("input_conv", 0)
        self.conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim) if kernel else None
        self.drop = nn.Dropout(cfg["dropout"])
        self.blocks = nn.ModuleList(Block(dim, cfg["heads"], cfg["ff_mult"], cfg["dropout"], causal=False,
                                          rope=cfg.get("rope", False)) for _ in range(cfg["layers"]))
        self.norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleList(nn.Linear(dim, self.size) for _ in range(self.levels - 1))
        self.apply(init_weights)

    def forward(self, codes, tags, level):
        """codes (B, Q, W) with self.mask at hidden positions, tags (B, T), level int in 1..Q-1 -> logits (B, W, size)."""
        b, q, w = codes.shape
        x = sum(emb(codes[:, i]) for i, emb in enumerate(self.codes)) + self.position(torch.arange(w, device=codes.device))
        if self.conv is not None:
            x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
        prefix = torch.cat([self.tags(tags), self.target.weight[level].expand(b, 1, -1)], dim=1)
        x = self.drop(torch.cat([prefix, x], dim=1))
        for block in self.blocks:
            x = block(x)
        return self.heads[level - 1](self.norm(x[:, prefix.shape[1]:]))


def mask_for_training(tokens, level, mask_id, generator=None):
    """Hide levels above `level` entirely and a random cosine-scheduled share of `level`; returns inputs and the mask."""
    b, q, w = tokens.shape
    u = torch.rand(b, 1, device=tokens.device, generator=generator)
    count = (torch.cos(u * math.pi / 2) * w).ceil().clamp(min=1)
    scores = torch.rand(b, w, device=tokens.device, generator=generator)
    hidden = scores.argsort(dim=1).argsort(dim=1) < count  # `count` random positions per row
    inputs = tokens.clone()
    inputs[:, level + 1:] = mask_id
    inputs[:, level] = torch.where(hidden, torch.full_like(inputs[:, level], mask_id), inputs[:, level])
    return inputs, hidden


def masked_loss(logits, target, hidden):
    ce = F.cross_entropy(logits.float().permute(0, 2, 1), target, reduction="none")
    hit = (logits.argmax(dim=-1) == target).float()
    n = hidden.float().sum().clamp(min=1)
    return (ce * hidden).sum() / n, (hit * hidden).sum() / n


def _logits(model, codes, tags, level, cfg_scale):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if cfg_scale == 1:
            return model(codes, tags, level).float()
        cond, uncond = model(torch.cat([codes, codes]), torch.cat([tags, torch.zeros_like(tags)]), level).float().chunk(2)
    return uncond + cfg_scale * (cond - uncond)


@torch.no_grad()
def fill_window(model, codes, tags, steps, temperature, top_k, generator, cfg_scale=1.0):
    """codes (B, Q, W): level 0 real, other levels either known or model.mask -> every mask filled, level by level."""
    codes = codes.clone()
    b, q, w = codes.shape
    for level in range(1, q):
        n_steps = steps[level - 1]
        for s in range(n_steps):
            hidden = codes[:, level] == model.mask
            if not hidden.any():
                break
            logits = _logits(model, codes, tags, level, cfg_scale) / temperature
            if top_k:
                logits = logits.masked_fill(logits < logits.topk(top_k, dim=-1).values[..., -1:], -math.inf)
            probs = logits.softmax(dim=-1)
            sample = torch.multinomial(probs.flatten(0, 1), 1, generator=generator).view(b, w)
            confidence = probs.gather(-1, sample[..., None])[..., 0].log()
            # MaskGIT: a little Gumbel noise on the confidence early on, none at the last step
            noise = -torch.log(-torch.log(torch.rand(b, w, device=codes.device, generator=generator).clamp(1e-9, 1 - 1e-9)))
            confidence = confidence + temperature * (1 - (s + 1) / n_steps) * noise
            confidence = confidence.masked_fill(~hidden, math.inf)
            n_hidden = hidden.sum(dim=1, keepdim=True)
            keep_hidden = (n_hidden.float() * math.cos(math.pi / 2 * (s + 1) / n_steps)).floor().long()
            if s == n_steps - 1:
                keep_hidden.zero_()
            rank = confidence.argsort(dim=1).argsort(dim=1)
            still = rank < keep_hidden  # the least confident stay hidden
            reveal = hidden & ~still
            codes[:, level] = torch.where(reveal, sample, codes[:, level])
    return codes


@torch.no_grad()
def fill(model, coarse, tags, steps, temperature, top_k, generator, cfg_scale=1.0, overlap=None):
    """coarse (B, T) real or generated level 0 of any length -> (B, Q, T). Tracks longer than the window are filled in
    overlapping windows; the overlap of each window with the previous one is kept as known context."""
    b, total = coarse.shape
    w = model.window
    overlap = w // 4 if overlap is None else overlap
    codes = torch.full((b, model.levels, total), model.mask, dtype=torch.long, device=coarse.device)
    codes[:, 0] = coarse
    start = 0
    while True:
        end = min(total, start + w)
        codes[:, :, start:end] = fill_window(model, codes[:, :, start:end], tags, steps, temperature, top_k, generator,
                                             cfg_scale)
        if end == total:
            return codes
        start = end - overlap
