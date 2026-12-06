"""1D convolutional VQ-VAE over log-mel frames with EMA VQ or FSQ quantisation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels), nn.GELU(), nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels), nn.GELU(), nn.Conv1d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


def res_stack(channels, blocks):
    return nn.Sequential(*[ResBlock(channels, 3 ** i) for i in range(blocks)])


class EMAQuantizer(nn.Module):
    """Vector quantiser with EMA codebook updates and dead-code restarts."""

    def __init__(self, dim, size, beta, decay, dead_threshold, dead_every, eps=1e-5):
        super().__init__()
        self.size, self.beta, self.decay, self.eps = size, beta, decay, eps
        self.dead_threshold, self.dead_every = dead_threshold, dead_every
        self.register_buffer("embedding", torch.randn(size, dim))
        self.register_buffer("cluster_size", torch.ones(size))
        self.register_buffer("embed_avg", self.embedding.clone())
        self.register_buffer("initialised", torch.tensor(False))
        self.register_buffer("updates", torch.tensor(0))

    @torch.no_grad()
    def _sample(self, flat, count):
        picks = torch.randint(0, flat.shape[0], (count,), device=flat.device)
        return flat[picks]

    @torch.no_grad()
    def _update(self, flat, indices):
        if not self.initialised:
            self.embedding.copy_(self._sample(flat, self.size))
            self.embed_avg.copy_(self.embedding)
            self.initialised.fill_(True)
        counts = torch.bincount(indices, minlength=self.size).float()
        totals = torch.zeros_like(self.embed_avg).index_add_(0, indices, flat)
        self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.embed_avg.mul_(self.decay).add_(totals, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.eps) / (n + self.size * self.eps) * n
        self.embedding.copy_(self.embed_avg / smoothed.unsqueeze(1))
        self.updates += 1
        if self.updates % self.dead_every == 0:
            dead = self.cluster_size < self.dead_threshold
            if dead.any():
                fresh = self._sample(flat, int(dead.sum()))
                self.embedding[dead] = fresh
                self.embed_avg[dead] = fresh
                self.cluster_size[dead] = 1.0

    def forward(self, z):
        flat = z.permute(0, 2, 1).reshape(-1, z.shape[1])
        indices = torch.cdist(flat.detach(), self.embedding).argmin(dim=1)
        if self.training:
            self._update(flat.detach(), indices)
            indices = torch.cdist(flat.detach(), self.embedding).argmin(dim=1)
        quantised = self.embedding[indices].view(z.shape[0], z.shape[2], -1).permute(0, 2, 1)
        commit = self.beta * F.mse_loss(z, quantised.detach())
        return z + (quantised - z).detach(), indices.view(z.shape[0], z.shape[2]), commit


class ResidualVQ(nn.Module):
    """Stack of EMA quantisers where each level encodes the residual of the previous one."""

    def __init__(self, levels, *args):
        super().__init__()
        self.levels = nn.ModuleList(EMAQuantizer(*args) for _ in range(levels))
        self.size = self.levels[0].size

    def forward(self, z, keep=None):
        """keep (B,): how many levels each item passes on to the decoder (level dropout); None passes all of them.
        Every level is still quantised, so the tokens and the commitment loss do not depend on keep.
        self.first holds the level-0 output of the last call, for the chroma head."""
        residual, total, indices, commit = z, 0, [], 0
        for i, level in enumerate(self.levels):
            quantised, codes, loss = level(residual)
            residual = residual - quantised.detach()
            if i == 0:
                self.first = quantised
            total = total + (quantised if keep is None else quantised * (keep > i).view(-1, 1, 1))
            indices.append(codes)
            commit = commit + loss
        return total, torch.stack(indices, dim=1), commit


class FSQ(nn.Module):
    """Finite scalar quantisation: each dimension is rounded onto a small fixed grid."""

    def __init__(self, levels, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.register_buffer("levels", torch.tensor(levels))
        self.register_buffer("basis", torch.cumprod(torch.tensor([1] + levels[:-1]), 0))
        self.size = int(torch.tensor(levels).prod())

    def forward(self, z):
        z = z.permute(0, 2, 1)
        half = (self.levels - 1) * (1 + self.eps) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        bounded = torch.tanh(z + torch.atanh(offset / half)) * half - offset
        rounded = bounded + (bounded.round() - bounded).detach()
        half_width = self.levels // 2
        indices = ((rounded.round().long() + half_width) * self.basis).sum(dim=-1)
        return (rounded / half_width).permute(0, 2, 1), indices, torch.zeros((), device=z.device)


class VQVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        channels, blocks = cfg["channels"], cfg["res_blocks"]
        if cfg["quantizer"] == "fsq":
            self.quantizer = FSQ(list(cfg["fsq_levels"]))
            code_dim = len(cfg["fsq_levels"])
        else:
            code_dim = cfg["code_dim"]
            args = (code_dim, cfg["codebook_size"], cfg["commitment_beta"], cfg["ema_decay"],
                    cfg["dead_code_threshold"], cfg["dead_code_every"])
            self.quantizer = ResidualVQ(cfg["rvq_levels"], *args) if cfg["quantizer"] == "rvq" else EMAQuantizer(*args)

        encoder = [nn.Conv1d(cfg["n_mels"], channels[0], 7, padding=3), res_stack(channels[0], blocks)]
        for a, b in zip(channels, channels[1:] + channels[-1:]):
            encoder += [nn.Conv1d(a, b, 4, stride=2, padding=1), res_stack(b, blocks)]
        encoder += [nn.GroupNorm(8, channels[-1]), nn.GELU(), nn.Conv1d(channels[-1], code_dim, 1)]
        self.encoder = nn.Sequential(*encoder)

        reversed_ch = channels[::-1]
        decoder = [nn.Conv1d(code_dim, reversed_ch[0], 3, padding=1), res_stack(reversed_ch[0], blocks)]
        for a, b in zip(reversed_ch[:1] + reversed_ch, reversed_ch):
            decoder += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(a, b, 3, padding=1), res_stack(b, blocks)]
        decoder += [nn.GroupNorm(8, reversed_ch[-1]), nn.GELU(), nn.Conv1d(reversed_ch[-1], cfg["n_mels"], 7, padding=3)]
        self.decoder = nn.Sequential(*decoder)
        # Optional: predict the chroma of each token frame from level 0 alone, so level 0 has to carry the notes.
        self.chroma_head = None
        if cfg.get("chroma_head"):
            self.chroma_head = nn.Sequential(nn.Conv1d(code_dim, 256, 3, padding=1), nn.GELU(), nn.Conv1d(256, 12, 1))

    def quantise(self, z, keep=None):
        with torch.autocast("cuda", enabled=False):
            return self.quantizer(z.float()) if keep is None else self.quantizer(z.float(), keep)

    def forward(self, mel, keep=None):
        quantised, indices, commit = self.quantise(self.encoder(mel), keep)
        return self.decoder(quantised), indices, commit

    def chroma(self):
        """Chroma prediction (B, 12, tokens) from the level-0 output of the last forward call."""
        return self.chroma_head(self.quantizer.first)

    @torch.no_grad()
    def encode(self, mel):
        return self.quantise(self.encoder(mel))[1]
