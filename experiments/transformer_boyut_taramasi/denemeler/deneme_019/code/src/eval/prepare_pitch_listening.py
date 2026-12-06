"""Small exploratory listening check, reusing the final training sample tokens.

This is a pipeline diagnosis, not the pre-registered 40-pair augmentation test.
No Transformer training or new Transformer sampling takes place.
"""
import json
from pathlib import Path
import random
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.mel_dataset import load_split
from src.eval.coarse_level_test import PAGE
from src.eval.vocoder_comparison import loudness_match
from src.generate.render import TokenRenderer, VocosVocoder


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    run = Path('experiments/transformer_style10_ton_kaydirma')
    out = run / 'melodi_teshis'
    page = out / 'sayfa'
    audio_dir = page / 'audio'
    audio_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((run / 'config_resolved.yaml').read_text(encoding='utf-8'))
    rows = sorted(load_split(cfg['data']['manifest'], 'validation'), key=lambda r: r['track_id'])
    renderer = TokenRenderer(cfg['renderer_checkpoint'], 'cuda', batch=1)
    vocos = VocosVocoder(device='cuda')
    rng = random.Random(20261119)
    items, key = [], {}
    for i, style in enumerate(('jazz', 'ambient', 'electronic', 'classical'), 1):
        generated_path = run / 'samples/step_0100000' / f'{style}_tokens.npy'
        generated = np.load(generated_path).astype(np.int64)
        frames = generated.shape[1]
        row = next(r for r in rows if r['style'] == style)
        token_path = Path(cfg['data']['token_dir']) / f"{row['track_id']}.npy"
        real = np.load(token_path).astype(np.int64)
        start = max(0, (real.shape[1] - frames) // 2)
        real = real[:, start:start + frames]
        if real.shape != generated.shape:
            raise ValueError(f'Short validation track: {row["track_id"]}')
        mel_path = Path('data/cache/mel') / f"{row['track_id']}.npy"
        mel = np.array(np.load(mel_path, mmap_mode='r')[:, start * renderer.stride:(start + frames) * renderer.stride], dtype=np.float32)
        versions = {
            'real_mel_vocos': vocos(mel),
            'real_tokens_renderer_vocos': vocos(renderer.render(torch.from_numpy(real).to('cuda'), 'renderer', seed=0)),
            'generated_tokens_renderer_vocos': vocos(renderer.render(torch.from_numpy(generated).to('cuda'), 'renderer', seed=0)),
        }
        order = list(versions)
        rng.shuffle(order)
        group = f'grup{i:02d}'
        clips = []
        for letter, version in zip('XYZ', order):
            clip_id = f'{group}_{letter}'
            sf.write(audio_dir / f'{clip_id}.wav', loudness_match(versions[version], 22050), 22050, subtype='PCM_16')
            clips.append({'letter': letter, 'file': f'audio/{clip_id}.wav'})
            key[clip_id] = {'version': version, 'style': style, 'track_id': row['track_id'],
                            'start_token': start, 'token_frames': frames, 'generated_source': str(generated_path)}
        items.append({'id': group, 'style': style, 'clips': clips})
        print(f'{style}: 3 clips ready ({frames * 1024 / 22050:.2f} seconds)', flush=True)
    html = PAGE.replace('__ITEMS__', json.dumps(items, ensure_ascii=False)).replace('coarse-level-test', 'pitch-pipeline-diagnosis-v1')
    html = html.replace('<p class="meta">', '<p class="meta">Bu küçük testte gerçek müzikten yeniden oluşturulan iki sürüm ve modelin bağımsız üretimi bulunur. Aynı stildedirler; aynı beste değildirler. Bu, taban–kopyalı model karşılaştırması değildir.</p><p class="meta">', 1)
    (page / 'index.html').write_text(html, encoding='utf-8')
    (out / 'cevap_anahtari.json').write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'README.md').write_text('Exploratory pipeline diagnosis: four styles, three 10-second clips each.\n'
        'Real validation mel -> Vocos; same real tokens -> renderer -> Vocos; final-step generated tokens -> same renderer -> Vocos.\n'
        'All clips loudness matched to -20 LUFS with peak limiting. Generated tokens reused from step 100000 (best checkpoint).\n'
        'Real references and independent generations are different compositions. Not the preregistered augmentation comparison.\n'
        'Ratings: 1 no melody, 3 intermittent melody, 5 clear melody. Key stored separately.\n', encoding='utf-8')
    print(f'READY: {page}', flush=True)


if __name__ == '__main__':
    main()
