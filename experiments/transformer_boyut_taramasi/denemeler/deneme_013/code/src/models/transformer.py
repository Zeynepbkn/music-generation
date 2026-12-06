"""Decoder-only Transformer over RVQ tokens in the delay pattern, conditioned on tags and timing, with CFG sampling."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.token_dataset import FRAME_RATE


def fourier(x, count):
    angles = x[..., None] * (2 ** torch.arange(count, device=x.device) * math.pi)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


def rotary(x, base=10000.0):
    """Rotary position embedding on (B, H, N, D): attention scores then depend on relative position."""
    n, d = x.shape[-2], x.shape[-1]
    freq = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angle = torch.arange(n, device=x.device, dtype=torch.float32)[:, None] * freq
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, dim, heads, ff_mult, dropout, causal=True, rope=False):
        super().__init__()
        self.heads, self.dropout, self.causal, self.rope = heads, dropout, causal, rope
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_mult * dim), nn.GELU(), nn.Linear(ff_mult * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.rope:
            q, k = rotary(q), rotary(k)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(h.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(self.norm2(x)))


class MusicTransformer(nn.Module):
    """Tag tokens and two timing tokens (window start, track length) form a prefix before the summed level embeddings."""

    def __init__(self, cfg, n_tags):
        super().__init__()
        dim, self.levels, self.size = cfg["dim"], cfg["levels"], cfg["codebook_size"]
        self.window, self.max_seconds, self.features = cfg["window"], cfg["max_seconds"], cfg["fourier_features"]
        self.codes = nn.ModuleList(nn.Embedding(self.size + 2, dim) for _ in range(self.levels))
        self.tags = nn.Embedding(n_tags + 1, dim)
        self.timing = nn.ModuleList(nn.Sequential(nn.Linear(2 * self.features, dim), nn.GELU(), nn.Linear(dim, dim))
                                    for _ in range(2))
        self.position = nn.Embedding(self.window, dim)
        self.drop = nn.Dropout(cfg["dropout"])
        self.blocks = nn.ModuleList(Block(dim, cfg["heads"], cfg["ff_mult"], cfg["dropout"]) for _ in range(cfg["layers"]))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, self.levels * self.size)
        self.apply(init_weights)

    def forward(self, seq, tags, seconds):
        """seq (B, Q, W) delayed tokens -> logits (B, Q, W, codebook_size) for the following column."""
        b, q, w = seq.shape
        audio = sum(emb(seq[:, i]) for i, emb in enumerate(self.codes)) + self.position(torch.arange(w, device=seq.device))
        timing = [net(fourier(seconds[:, i] / self.max_seconds, self.features)) for i, net in enumerate(self.timing)]
        prefix = torch.cat([self.tags(tags), torch.stack(timing, dim=1)], dim=1)
        x = self.drop(torch.cat([prefix, audio], dim=1))
        for block in self.blocks:
            x = block(x)
        out = self.head(self.norm(x[:, prefix.shape[1]:]))
        return out.view(b, w, q, self.size).permute(0, 2, 1, 3)


def token_loss(logits, target, pad):
    """Cross-entropy overall and per RVQ level, ignoring the delay padding."""
    ce = F.cross_entropy(logits.float().permute(0, 3, 1, 2), target, ignore_index=pad, reduction="none")
    mask = (target != pad).float()
    per_level = (ce * mask).sum(dim=(0, 2)) / mask.sum(dim=(0, 2)).clamp(min=1)
    return (ce * mask).sum() / mask.sum(), per_level


def undelay(stream, frames):
    """Inverse of the delay pattern: frame f of level k sits at column f + 1 + k of the BOS-prefixed stream."""
    return torch.stack([stream[:, k, 1 + k:1 + k + frames] for k in range(stream.shape[1])], dim=1)


@torch.no_grad()
def generate(model, tags, frames, cfg_scale, temperature, top_k, generator, total_seconds=None, progress=None, forced=None,
             prefix=None):
    """Sample (B, Q, frames) tokens column by column; past the window the context slides, as in training crops.
    forced (B, F, frames): the first F RVQ levels are taken from it instead of sampled (coarse-level tests).
    prefix (B, Q, P): real starting frames at every level, followed by a sampled continuation. No future frames are
    exposed. Mutually exclusive with forced. Existing sampling behavior is unchanged when prefix is None."""
    b, q, device = tags.shape[0], model.levels, tags.device
    if prefix is not None:
        if forced is not None:
            raise ValueError("prefix and forced are mutually exclusive")
        if prefix.ndim != 3 or prefix.shape[:2] != (b, q) or not 0 < prefix.shape[2] <= frames:
            raise ValueError("prefix must have shape (batch, levels, 1..frames)")
        if prefix.dtype != torch.long or prefix.device != device:
            raise ValueError("prefix must contain long token IDs on the model input device")
        if bool(((prefix < 0) | (prefix >= model.size)).any()):
            raise ValueError("prefix token IDs must be inside the codebook")
    pad, bos = model.size, model.size + 1
    total = torch.full((b,), frames / FRAME_RATE if total_seconds is None else total_seconds, device=device)
    stream = torch.full((b, q, frames + q), pad, dtype=torch.long, device=device)
    stream[:, :, 0] = bos
    level = torch.arange(q, device=device)
    both_tags = torch.cat([tags, torch.zeros_like(tags)])
    for col in range(1, frames + q):
        lo = max(0, col - model.window)
        seconds = torch.stack([torch.full((b,), max(0, lo - 1) / FRAME_RATE, device=device), total], dim=1)
        context = stream[:, :, lo:col]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if cfg_scale == 1:
                logits = model(context, tags, seconds)[:, :, -1].float()
            else:
                cond, uncond = model(torch.cat([context, context]), both_tags, torch.cat([seconds, seconds]))[:, :, -1].float().chunk(2)
                logits = uncond + cfg_scale * (cond - uncond)
        logits = logits / temperature
        if top_k:
            logits = logits.masked_fill(logits < logits.topk(top_k, dim=-1).values[..., -1:], -math.inf)
        codes = torch.multinomial(logits.softmax(dim=-1).flatten(0, 1), 1, generator=generator).view(b, q)
        frame = col - 1 - level
        if prefix is not None:
            at = frame.clamp(0, prefix.shape[2] - 1)
            codes = torch.where(((frame >= 0) & (frame < prefix.shape[2]))[None],
                                prefix[:, torch.arange(q, device=device), at], codes)
        if forced is not None:
            known = forced.shape[1]
            at = frame[:known].clamp(0, frames - 1)
            codes[:, :known] = forced[:, torch.arange(known, device=device), at]
        stream[:, :, col] = torch.where((frame >= 0) & (frame < frames), codes, torch.full_like(codes, pad))
        if progress and col % 500 == 0:
            progress(col, frames + q - 1)
    return undelay(stream, frames)
