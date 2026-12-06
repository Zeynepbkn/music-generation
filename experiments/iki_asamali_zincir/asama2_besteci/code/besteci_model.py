"""asama2_besteci: style-conditioned rectified-flow DiT over the 88-key note roll (on_kayit §2).

The asama1 / hibrit v2 body (768 x 16 blocks, 12 heads, QK-norm, adaLN-single with a learned per-block offset,
rectified flow x_t = t * data + (1 - t) * noise, velocity target, t ~ logit-normal(0, 1)); the data is the per-key
normalised note roll (frames x 88) instead of a VAE latent; style is the only condition (null index = n_styles).
CFG between style and null style (as hibrit v2)."""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "asama1_seslestirici", "kod"))
from model import Block, timestep_embedding  # noqa: E402  (asama1_seslestirici/kod/model.py)


class RollDiT(nn.Module):
    def __init__(self, cfg, n_styles, frames):
        super().__init__()
        dim, c = cfg["dim"], cfg["keys"]
        self.n_styles, self.dim, self.keys = n_styles, dim, c
        self.inp = nn.Linear(c, dim)
        self.pos = nn.Parameter(torch.randn(1, frames, dim) * 0.02)
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.style = nn.Embedding(n_styles + 1, dim)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList(Block(dim, cfg["heads"], cfg["ff_mult"], cfg["dropout"]) for _ in range(cfg["layers"]))
        self.out_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.out_mod = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, c)
        for m in (self.mod[1], self.out_mod, self.out):  # adaLN-zero
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, t, style):
        cond = self.time(timestep_embedding(t, self.dim)) + self.style(style)
        mod = self.mod(cond)
        h = self.inp(x) + self.pos[:, :x.shape[1]]
        for block in self.blocks:
            h = block(h, mod)
        shift, scale = self.out_mod(F.silu(cond)).chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + scale[:, None]) + shift[:, None])


def losses(model, data, style, generator=None):
    b = data.shape[0]
    t = torch.sigmoid(torch.randn(b, device=data.device, generator=generator))
    noise = torch.randn(data.shape, device=data.device, generator=generator)
    x_t = t[:, None, None] * data + (1 - t[:, None, None]) * noise
    return F.mse_loss(model(x_t, t, style).float(), (data - noise).float())


@torch.no_grad()
def sample(model, style, frames, steps, cfg_scale, generator):
    """Euler from noise to data; returns normalised rolls (b, frames, keys)."""
    b, device = style.shape[0], style.device
    x = torch.randn(b, frames, model.keys, device=device, generator=generator)
    null = torch.full_like(style, model.n_styles)
    for i in range(steps):
        t = torch.full((b,), i / steps, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([style, null])).float()
        v_c, v_u = v.chunk(2)
        x = x + (v_u + cfg_scale * (v_c - v_u)) / steps
    return x


def to_roll(x, mean, std):
    """normalised (b, n, 88) -> probabilities in [0, 1]."""
    return (x * std + mean).clamp(0, 1)
