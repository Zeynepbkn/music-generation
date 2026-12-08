"""acik_ortuk_karsilastirma v2b: hibrit_v2_repa/kod/model.py with the published MIDI-REPA alignment (arXiv 2610.20967):
projector = single-layer temporal Conv1d(dim -> 88, kernel repa_kernel) after block repa_layer; target = binary roll
(soft roll > repa_threshold); loss = negative mean cosine similarity over the frames whose target has a note.
Everything else unchanged. Original docstring of hibrit_v2_repa:

hibrit_v2_repa: style-conditioned flow matching DiT on frozen ACE-Step VAE latents, trained from scratch.

Same rectified flow as hibrit_gizil_pilotu/kod/model.py (x_t = t * data + (1 - t) * noise, velocity target,
t ~ logit-normal(0, 1), adaLN-single with a learned per-block offset, CFG with a null style). Changes, all in
on_kayit_karar_kurali.md §2:
- larger (config.yaml model.*);
- QK-norm: RMSNorm on queries and keys per head before attention (against the bf16 collapse of hibrit v1 at step
  ~35.8k; Inf-DiT, arXiv 2405.04312);
- MIDI-REPA head: after block `repa_layer`, a 2-layer MLP predicts the 88-key Basic Pitch note posteriorgram of the
  same latent frame; BCE against the soft target, weight `repa_weight`, at every t (MIDI-REPA, arXiv 2610.20967,
  uses a transcribed piano roll at an early layer over the whole flow trajectory). The head is used only in training."""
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


class LatentDiT(nn.Module):
    def __init__(self, cfg, n_styles, frames):
        super().__init__()
        dim, c = cfg["dim"], cfg["latent_channels"]
        self.n_styles, self.dim, self.repa_layer = n_styles, dim, cfg["repa_layer"]
        self.repa_threshold = cfg["repa_threshold"]
        self.inp = nn.Linear(c, dim)
        self.pos = nn.Parameter(torch.randn(1, frames, dim) * 0.02)
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.style = nn.Embedding(n_styles + 1, dim)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList(Block(dim, cfg["heads"], cfg["ff_mult"], cfg["dropout"]) for _ in range(cfg["layers"]))
        self.out_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.out_mod = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, c)
        self.repa = nn.Conv1d(dim, KEYS, cfg["repa_kernel"], padding=cfg["repa_kernel"] // 2)  # MIDI-REPA projector
        for m in (self.mod[1], self.out_mod, self.out):  # adaLN-zero: every block starts as the identity
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, t, style, with_repa=False):
        cond = self.time(timestep_embedding(t, self.dim)) + self.style(style)
        mod = self.mod(cond)
        h = self.inp(x) + self.pos[:, :x.shape[1]]
        repa = None
        for i, block in enumerate(self.blocks, start=1):
            h = block(h, mod)
            if with_repa and i == self.repa_layer:
                repa = self.repa(h.transpose(1, 2)).transpose(1, 2)  # (b, n, 88)
        shift, scale = self.out_mod(F.silu(cond)).chunk(2, dim=-1)
        v = self.out(self.out_norm(h) * (1 + scale[:, None]) + shift[:, None])
        return (v, repa) if with_repa else v


def losses(model, data, roll, style, generator=None):
    """(flow MSE, MIDI-REPA loss) at a logit-normal t; `generator` fixes noise and t (validation). roll in [0, 1].
    MIDI-REPA loss: -mean cosine(projection, binary roll) over the frames with at least one note (0 if none)."""
    b = data.shape[0]
    t = torch.sigmoid(torch.randn(b, device=data.device, generator=generator))
    noise = torch.randn(data.shape, device=data.device, generator=generator)
    x_t = t[:, None, None] * data + (1 - t[:, None, None]) * noise
    v, proj = model(x_t, t, style, with_repa=True)
    flow = F.mse_loss(v.float(), (data - noise).float())
    target = (roll > model.repa_threshold).float()
    active = target.sum(-1) > 0  # (b, n) frames with symbolic activity
    if not active.any():
        return flow, flow.new_zeros(())
    cos = F.cosine_similarity(proj.float(), target, dim=-1, eps=1e-8)
    return flow, -cos[active].mean()


@torch.no_grad()
def sample(model, style, frames, channels, steps, cfg_scale, generator):
    """Euler from noise (t = 0) to data (t = 1) with classifier-free guidance; returns normalised latents."""
    b, device = style.shape[0], style.device
    x = torch.randn(b, frames, channels, device=device, generator=generator)
    null = torch.full_like(style, model.n_styles)
    for i in range(steps):
        t = torch.full((b,), i / steps, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([style, null])).float()
        v_c, v_u = v.chunk(2)
        x = x + (v_u + cfg_scale * (v_c - v_u)) / steps
    return x
