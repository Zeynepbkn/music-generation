"""Check delay alignment, causal attention and prefix preservation without training."""
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.token_dataset import delayed_window
from src.models.transformer import MusicTransformer, generate, undelay


def main():
    torch.manual_seed(23)
    torch.set_num_threads(2)
    cfg = dict(dim=32, levels=4, codebook_size=16, window=24, max_seconds=1200,
               fourier_features=4, dropout=0.0, heads=2, ff_mult=2, layers=2)
    model = MusicTransformer(cfg, 2).eval()
    real = torch.randint(0, 16, (1, 4, 12))
    stream = torch.from_numpy(delayed_window(real[0].numpy(), 0, 16, 16, 17))[None]
    assert torch.equal(undelay(stream, 12), real)
    for start in (1, 3, 7):
        assert np.array_equal(delayed_window(real[0].numpy(), start, 7, 16, 17), stream[0, :, start:start + 7].numpy())
    tags, seconds = torch.tensor([[1, 0]]), torch.tensor([[0., 180.]])
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        full = model(stream[:, :, :12], tags, seconds)
        error = max(float((model(stream[:, :, :n], tags, seconds)[:, :, -1] - full[:, :, n - 1]).abs().max())
                    for n in (1, 3, 6, 10))
        assert error < 1e-5, error
        changed = stream[:, :, :12].clone()
        changed[:, :, 6:] = torch.randint(0, 16, changed[:, :, 6:].shape)
        causal_error = float((model(changed, tags, seconds)[:, :, :6] - full[:, :, :6]).abs().max())
        assert causal_error < 1e-5, causal_error
        def sample(prefix=None, forced=None):
            return generate(model, tags, 12, 3., 1., 8, torch.Generator().manual_seed(7),
                            total_seconds=180., prefix=prefix, forced=forced)
        assert torch.equal(sample(), sample(prefix=None))
        prompted = sample(prefix=real[:, :, :5])
        assert torch.equal(prompted[:, :, :5], real[:, :, :5])
        assert torch.equal(sample(prefix=real), real)
        forced = sample(forced=real[:, :1])
        assert torch.equal(forced[:, :1], real[:, :1])
        try:
            sample(prefix=real, forced=real)
        except ValueError:
            pass
        else:
            raise AssertionError('conflicting conditioning accepted')
    result = dict(delay_roundtrip=True, delayed_crops=True, train_vs_incremental_max_error=error,
                  future_leakage_max_error=causal_error, prefix_preserved=True, full_prefix_preserved=True,
                  coarse_forcing_preserved=True)
    out = Path('experiments/transformer_style10_ton_kaydirma/devam_teshis')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'kod_kontrolu.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
