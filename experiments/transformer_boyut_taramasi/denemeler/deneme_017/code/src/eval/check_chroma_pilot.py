"""Meaningful CPU checks before training the chroma adapter."""
from pathlib import Path
import sys
import warnings
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.chroma_guides import chroma_guide, guide_window
from src.models.guided_transformer import GuidedMusicTransformer, tensor_guide_window, generate_guided
from src.models.transformer import MusicTransformer, generate, token_loss


def main():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    cfg = dict(dim=32, levels=4, codebook_size=16, window=24, max_seconds=1200,
               fourier_features=4, dropout=0., heads=2, ff_mult=2, layers=2)
    base = MusicTransformer(cfg, 2).eval()
    model = GuidedMusicTransformer(cfg, 2, width=32).eval()
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('guide_adapter.') for k in missing)
    seq = torch.randint(0, 16, (2, 4, 10))
    tags, seconds = torch.tensor([[1, 0], [2, 0]]), torch.tensor([[0., 180.], [1., 180.]])
    guide = torch.rand(2, 13, 13)
    valid = torch.ones(2, 13, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(base(seq, tags, seconds), model(seq, tags, seconds, guide, valid))
    frozen_before = {k: v.clone() for k, v in base.state_dict().items()}
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith('guide_adapter.'))
    optimizer = torch.optim.AdamW(model.guide_adapter.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        loss = token_loss(model(seq, tags, seconds, guide, valid), torch.randint(0, 16, seq.shape), 16)[0]
        loss.backward()
        assert model.guide_adapter.output.weight.grad.abs().sum() > 0
        optimizer.step()
    assert all(torch.equal(model.state_dict()[k], v) for k, v in frozen_before.items())
    with torch.no_grad():
        assert torch.equal(model(seq, tags, seconds), base(seq, tags, seconds))
        a = model(seq, tags, seconds, guide, valid)
        b = model(seq, tags, seconds, guide.flip(1), valid)
        assert (a-b).abs().max() > 1e-5
        changed = seq.clone()
        changed[:, :, 5:] = (changed[:, :, 5:]+1) % 16
        c = model(changed, tags, seconds, guide, valid)
        assert (a[:, :, :5]-c[:, :, :5]).abs().max() < 1e-5
    array = np.random.default_rng(4).random((18, 13)).astype(np.float32)
    for start in (0, 8, 16):
        memory, mask = guide_window(array, start, 8, 4)
        tm, tv = tensor_guide_window(torch.from_numpy(array)[None], start, 8, 4)
        assert np.array_equal(memory, tm[0].numpy()) and np.array_equal(mask, tv[0].numpy())
        for j in range(8):
            for k in range(4):
                frame = start+j-k
                if 0 <= frame < len(array):
                    assert np.array_equal(memory[3-k+j], array[frame])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        expected = generate(base, tags[:1], 12, 3., 1., 8, torch.Generator().manual_seed(7), 180.)
        actual = generate_guided(model, tags[:1], torch.rand(1, 12, 13), top_k=8, seed=7, use_guide=False)
        assert torch.equal(actual, expected)
    rate = 22050
    t = np.arange(rate, dtype=np.float32)/rate
    for freq, pitch in ((261.6256, 0), (391.9954, 7)):
        g = chroma_guide((.2*np.sin(2*np.pi*freq*t)).astype(np.float32), dict(sample_rate=rate, hop_length=256))
        assert g.shape == ((1+rate//256)//4, 13)
        assert np.argmax(g[3:-3, :12].mean(0)) == pitch
    print('PASS: pitch features, delay alignment at boundaries, warm start, adapter gradients, frozen baseline,')
    print('      acoustic causality, actual guide influence and unchanged no-guide generation')


if __name__ == '__main__':
    main()
