"""asama1_seslestirici: note-conditioned flow matching DiT on frozen ACE-Step VAE latents, trained from a random start
(PLAN.md §4.3, on_kayit §2).

The hibrit_v2_repa DiT (768 x 16, QK-norm, adaLN-single with a learned per-block offset, rectified flow
x_t = t * data + (1 - t) * noise, velocity target, t ~ logit-normal(0, 1)) with two changes:
- the 88-key Basic Pitch note roll of every latent frame is an INPUT: Linear(88 -> dim), added to the latent input
  of that frame; a dropped roll is replaced by a learned null-note vector (all frames);
- no REPA head.
CFG: conditional (style + notes) against fully unconditional (null style + null notes)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

KEYS = 88


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * 1000 * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(dtype) * self.weight.to(dtype)


class Block(nn.Module):
    def __init__(self, dim, heads, ff_mult, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = nn.Sequential(nn.Linear(dim, ff_mult * dim), nn.GELU(approximate="tanh"), nn.Dropout(dropout),
                                nn.Linear(ff_mult * dim, dim))
        self.table = nn.Parameter(torch.randn(6, dim) / dim ** 0.5)

    def forward(self, x, mod):
        b, n, d = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = (mod.view(b, 6, d) + self.table[None]).unbind(1)
        h = self.norm1(x) * (1 + scale1[:, None]) + shift1[:, None]
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + gate1[:, None] * self.proj(h.transpose(1, 2).reshape(b, n, d))
        h = self.norm2(x) * (1 + scale2[:, None]) + shift2[:, None]
        return x + gate2[:, None] * self.ff(h)


class NoteDiT(nn.Module):
    def __init__(self, cfg, n_styles, frames):
        super().__init__()
        dim, c = cfg["dim"], cfg["latent_channels"]
        self.n_styles, self.dim = n_styles, dim
        self.inp = nn.Linear(c, dim)
        self.notes = nn.Linear(KEYS, dim)
        self.null_notes = nn.Parameter(torch.randn(dim) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, frames, dim) * 0.02)
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.style = nn.Embedding(n_styles + 1, dim)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList(Block(dim, cfg["heads"], cfg["ff_mult"], cfg["dropout"]) for _ in range(cfg["layers"]))
        self.out_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.out_mod = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, c)
        for m in (self.mod[1], self.out_mod, self.out):  # adaLN-zero: every block starts as the identity
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, t, style, roll, keep_notes):
        """x (b, n, c) noisy latents, t (b,), style (b,) with n_styles = null, roll (b, n, 88) in [0, 1],
        keep_notes (b,) bool: False -> the null-note vector instead of the roll."""
        cond = self.time(timestep_embedding(t, self.dim)) + self.style(style)
        mod = self.mod(cond)
        notes = torch.where(keep_notes[:, None, None], self.notes(roll.to(x.dtype)),
                            self.null_notes.to(x.dtype)[None, None])
        h = self.inp(x) + notes + self.pos[:, :x.shape[1]]
        for block in self.blocks:
            h = block(h, mod)
        shift, scale = self.out_mod(F.silu(cond)).chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + scale[:, None]) + shift[:, None])


def losses(model, data, roll, style, keep_notes, generator=None):
    """Flow MSE at a logit-normal t; `generator` fixes noise and t (validation)."""
    b = data.shape[0]
    t = torch.sigmoid(torch.randn(b, device=data.device, generator=generator))
    noise = torch.randn(data.shape, device=data.device, generator=generator)
    x_t = t[:, None, None] * data + (1 - t[:, None, None]) * noise
    v = model(x_t, t, style, roll, keep_notes)
    return F.mse_loss(v.float(), (data - noise).float())


@torch.no_grad()
def sample(model, style, roll, channels, steps, cfg_scale, generator):
    """Euler from noise (t = 0) to data (t = 1); CFG between (style + notes) and (null style + null notes).
    style (b,), roll (b, n, 88) in [0, 1]; returns normalised latents (b, n, channels)."""
    b, frames, device = style.shape[0], roll.shape[1], style.device
    x = torch.randn(b, frames, channels, device=device, generator=generator)
    null = torch.full_like(style, model.n_styles)
    keep = torch.cat([torch.ones(b, dtype=torch.bool, device=device), torch.zeros(b, dtype=torch.bool, device=device)])
    for i in range(steps):
        t = torch.full((b,), i / steps, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([style, null]), torch.cat([roll, roll]),
                      keep).float()
        v_c, v_u = v.chunk(2)
        x = x + (v_u + cfg_scale * (v_c - v_u)) / steps
    return x
