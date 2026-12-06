"""Own-baseline Transformer plus a zero-initialized, time-aligned chroma adapter."""
import math
import torch
from torch import nn

from src.models.transformer import MusicTransformer, fourier, undelay


def positions(length, dim, device, first=0):
    t = torch.arange(first, first + length, device=device, dtype=torch.float32)[:, None]
    rates = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(10000.) / dim))
    return torch.stack(((t * rates).sin(), (t * rates).cos()), dim=-1).flatten(-2)


class ChromaAdapter(nn.Module):
    def __init__(self, dim, levels, width=128):
        super().__init__()
        self.width, self.levels = width, levels
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, width)
        self.local = nn.Sequential(nn.Linear(13 * levels, width), nn.GELU(), nn.Linear(width, width))
        self.memory = nn.Sequential(nn.Linear(13, width), nn.GELU(), nn.Linear(width, width))
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.output = nn.Linear(width, dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, guide, valid):
        w, q = x.shape[1], self.levels
        if guide.shape != (x.shape[0], w + q - 1, 13) or valid.shape != guide.shape[:2]:
            raise ValueError('guide memory is not aligned with acoustic input columns')
        if not bool(valid.any(dim=1).all()):
            raise ValueError('each guide memory needs a valid frame')
        local = self.local(torch.cat([guide[:, q - 1 - k:q - 1 - k + w] for k in range(q)], dim=-1))
        query = self.query(self.norm(x)) + local + positions(w, self.width, x.device)
        memory = self.memory(guide) + positions(guide.shape[1], self.width, x.device, first=1-q)
        attended = self.attention(query, memory, memory, key_padding_mask=~valid, need_weights=False)[0]
        return self.output(attended + local).to(x.dtype)


class GuidedMusicTransformer(MusicTransformer):
    def __init__(self, cfg, n_tags, width=128):
        super().__init__(cfg, n_tags)
        self.guide_adapter = ChromaAdapter(cfg['dim'], cfg['levels'], width)
        self.guide_after = max(0, cfg['layers'] // 2 - 1)

    def forward(self, seq, tags, seconds, guide=None, guide_valid=None):
        if guide is None:
            return super().forward(seq, tags, seconds)
        b, q, w = seq.shape
        audio = sum(emb(seq[:, i]) for i, emb in enumerate(self.codes)) + self.position(torch.arange(w, device=seq.device))
        timing = [net(fourier(seconds[:, i] / self.max_seconds, self.features)) for i, net in enumerate(self.timing)]
        prefix = torch.cat([self.tags(tags), torch.stack(timing, dim=1)], dim=1)
        x = self.drop(torch.cat([prefix, audio], dim=1))
        n = prefix.shape[1]
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == self.guide_after:
                x = torch.cat((x[:, :n], x[:, n:] + self.guide_adapter(x[:, n:], guide, guide_valid)), dim=1)
        out = self.head(self.norm(x[:, n:]))
        return out.view(b, w, q, self.size).permute(0, 2, 1, 3)


def tensor_guide_window(guide, start, length, levels):
    indices = start - levels + 1 + torch.arange(length + levels - 1, device=guide.device)
    valid = (indices >= 0) & (indices < guide.shape[1])
    memory = guide[:, indices.clamp(0, guide.shape[1]-1)].clone()
    memory[:, ~valid] = 0
    return memory, valid[None].expand(guide.shape[0], -1)


@torch.no_grad()
def generate_guided(model, tags, guide, cfg_scale=3., temperature=1., top_k=250, seed=0,
                    total_seconds=180., use_guide=True, window=None):
    """Generate every acoustic token. The known chroma plan is not acoustic teacher forcing."""
    from src.data.token_dataset import FRAME_RATE
    b, frames, _ = guide.shape
    q, pad, bos, device = model.levels, model.size, model.size+1, tags.device
    limit = min(model.window, window or model.window)
    stream = torch.full((b, q, frames+q), pad, dtype=torch.long, device=device)
    stream[:, :, 0] = bos
    levels = torch.arange(q, device=device)
    rng = torch.Generator(device=device).manual_seed(seed)
    conditions = torch.cat((tags, torch.zeros_like(tags)))
    for col in range(1, frames+q):
        lo = max(0, col-limit)
        seconds = torch.tensor([[max(0, lo-1)/FRAME_RATE, total_seconds]], device=device).expand(b*2, -1)
        memory, valid = tensor_guide_window(guide, lo, col-lo, q)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            cond, uncond = model(torch.cat((stream[:, :, lo:col],)*2), conditions, seconds,
                                 torch.cat((memory,)*2) if use_guide else None,
                                 torch.cat((valid,)*2) if use_guide else None)[:, :, -1].float().chunk(2)
        logits = (uncond + cfg_scale*(cond-uncond))/temperature
        if top_k:
            logits = logits.masked_fill(logits < logits.topk(top_k, dim=-1).values[..., -1:], -math.inf)
        codes = torch.multinomial(logits.softmax(-1).flatten(0, 1), 1, generator=rng).view(b, q)
        frame = col-1-levels
        stream[:, :, col] = torch.where((frame >= 0) & (frame < frames), codes, pad)
    return undelay(stream, frames)
