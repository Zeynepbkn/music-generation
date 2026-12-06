"""Token-conditioned 2D U-Net that renders log-mel frames by flow matching from noise."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.vqvae import res_stack


def time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angles = t[:, None] * 1000 * freqs
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class FiLMBlock(nn.Module):
    """Residual block whose features are scaled and shifted by the flow time."""

    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, in_channels), nn.GELU(), nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.film = nn.Sequential(nn.GELU(), nn.Linear(time_dim, out_channels * 2))
        self.norm = nn.GroupNorm(8, out_channels)
        self.second = nn.Sequential(nn.GELU(), nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x, time):
        h = self.first(x)
        scale, shift = self.film(time)[:, :, None, None].chunk(2, dim=1)
        return self.skip(x) + self.second(self.norm(h) * (1 + scale) + shift)


class Attention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x):
        b, c, f, t = x.shape
        seq = self.norm(x).flatten(2).transpose(1, 2)
        return x + self.attn(seq, seq, seq, need_weights=False)[0].transpose(1, 2).view(b, c, f, t)


class TokenEncoder(nn.Module):
    """Turn RVQ tokens into a frequency-by-time map at mel resolution, using the frozen VQ-VAE codebooks."""

    def __init__(self, cfg, codebooks):
        super().__init__()
        self.register_buffer("codebooks", codebooks)
        self.n_mels, self.channels = cfg["n_mels"], cfg["cond_channels"]
        hidden = cfg["cond_hidden"]
        self.net = nn.Sequential(
            nn.Conv1d(codebooks.shape[-1], hidden, 3, padding=1), res_stack(hidden, cfg["cond_res_blocks"]),
            nn.Upsample(scale_factor=cfg["token_stride"], mode="nearest"), nn.Conv1d(hidden, hidden, 3, padding=1),
            res_stack(hidden, cfg["cond_res_blocks"]), nn.GroupNorm(8, hidden), nn.GELU(),
            nn.Conv1d(hidden, self.n_mels * self.channels, 1))

    def forward(self, tokens):
        levels = torch.arange(tokens.shape[1], device=tokens.device)[None, :, None]
        quantised = self.codebooks[levels, tokens.long()].sum(dim=1).permute(0, 2, 1)
        out = self.net(quantised)
        return out.view(out.shape[0], self.channels, self.n_mels, out.shape[-1])


class MelFlowUNet(nn.Module):
    def __init__(self, cfg, codebooks):
        super().__init__()
        channels, blocks = cfg["channels"], cfg["res_blocks"]
        time_dim = channels[0] * 4
        self.base = channels[0]
        self.time = nn.Sequential(nn.Linear(channels[0], time_dim), nn.GELU(), nn.Linear(time_dim, time_dim))
        self.tokens = TokenEncoder(cfg, codebooks)
        self.first = nn.Conv2d(1 + cfg["cond_channels"], channels[0], 3, padding=1)

        self.inject, self.down, self.pool = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        skips, current = [], channels[0]
        for i, width in enumerate(channels):
            self.inject.append(nn.Conv2d(cfg["cond_channels"], current, 1))
            level = nn.ModuleList()
            for _ in range(blocks):
                level.append(FiLMBlock(current, width, time_dim))
                current = width
                skips.append(current)
            self.down.append(level)
            self.pool.append(nn.Conv2d(current, current, 4, stride=2, padding=1) if i < len(channels) - 1 else nn.Identity())

        self.mid_a = FiLMBlock(current, current, time_dim)
        self.attention = Attention(current, cfg["attention_heads"])
        self.mid_b = FiLMBlock(current, current, time_dim)

        self.up, self.grow = nn.ModuleList(), nn.ModuleList()
        for i, width in reversed(list(enumerate(channels))):
            level = nn.ModuleList()
            for _ in range(blocks):
                level.append(FiLMBlock(current + skips.pop(), width, time_dim))
                current = width
            self.up.append(level)
            self.grow.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(current, current, 3, padding=1))
                             if i > 0 else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(8, current), nn.GELU(), nn.Conv2d(current, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def condition(self, tokens):
        return self.tokens(tokens)

    def forward(self, x, t, cond):
        time = self.time(time_embedding(t, self.base))
        h = self.first(torch.cat([x[:, None], cond], dim=1))
        skips = []
        for i, (level, pool) in enumerate(zip(self.down, self.pool)):
            h = h + self.inject[i](F.avg_pool2d(cond, 2 ** i))
            for block in level:
                h = block(h, time)
                skips.append(h)
            h = pool(h)
        h = self.mid_b(self.attention(self.mid_a(h, time)), time)
        for level, grow in zip(self.up, self.grow):
            for block in level:
                h = block(torch.cat([h, skips.pop()], dim=1), time)
            h = grow(h)
        return self.out(h)[:, 0]


def codebooks_from(vqvae_state):
    """Collect the RVQ codebooks of a VQ-VAE state dict as (levels, size, dim)."""
    keys = sorted((k for k in vqvae_state if k.startswith("quantizer.levels.") and k.endswith(".embedding")),
                  key=lambda k: int(k.split(".")[2]))
    return torch.stack([vqvae_state[k] for k in keys]).clone()


def flow_loss(model, mel, cond, noise, t):
    """Mean squared error on the velocity of the straight path from noise (t=0) to data (t=1)."""
    t_ = t[:, None, None]
    return F.mse_loss(model((1 - t_) * noise + t_ * mel, t, cond), mel - noise)


@torch.no_grad()
def heun_sample(model, tokens, steps, noise):
    """Integrate the learned flow from noise to a mel with Heun's method."""
    cond = model.condition(tokens)
    x = noise
    grid = torch.linspace(0, 1, steps + 1, device=x.device)
    for start, end in zip(grid[:-1], grid[1:]):
        t0, t1 = start.expand(x.shape[0]), end.expand(x.shape[0])
        slope = model(x, t0, cond)
        guess = x + (end - start) * slope
        x = x + (end - start) * 0.5 * (slope + model(guess, t1, cond))
    return x
