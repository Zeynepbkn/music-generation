"""Render the preregistered chroma pilot listening set, or analyse complete ratings."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.stats import wilcoxon
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.chroma_guides import chroma_guide
from src.data.token_dataset import FRAME_RATE
from src.eval.coarse_level_test import PAGE
from src.eval.vocoder_comparison import loudness_match
from src.generate.render import TokenRenderer, VocosVocoder
from src.models.guided_transformer import generate_guided
from src.train.train_chroma_pilot import EXP, load_pilot_model
from src.train.train_transformer import tag_ids


def analyse():
    out = EXP/'dinleme'
    key = json.loads((out/'cevap_anahtari.json').read_text(encoding='utf-8'))
    with (out/'puanlar.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ratings = {}
    for row in rows:
        if row['id'] in ratings or row['id'] not in key:
            raise ValueError('unknown or duplicated rating ID')
        if not row['melodi']:
            raise ValueError('finish all ratings before analysis')
        rating = int(row['melodi'])
        if not 1 <= rating <= 5:
            raise ValueError('rating must be 1..5')
        ratings[row['id']] = rating
    if set(ratings) != set(key):
        raise ValueError('incomplete listening set')
    grouped = {}
    for clip_id, meta in key.items():
        grouped.setdefault(meta['group'], {})[meta['version']] = ratings[clip_id]
    values = {v: np.array([r[v] for r in grouped.values()]) for v in ('real', 'baseline', 'guided')}
    diff = values['guided'] - values['baseline']
    p = float(wilcoxon(diff, alternative='two-sided').pvalue) if np.any(diff) else 1.
    valid = float(values['real'].mean()) >= 3.
    passed = valid and float(diff.mean()) >= .5 and p < .05
    result = dict(groups=len(grouped), mean={v:float(a.mean()) for v,a in values.items()},
                  guided_minus_baseline=float(diff.mean()), wilcoxon_p=p, reference_valid=valid,
                  passed=passed, decision='conditional pilot passed' if passed else 'pilot not confirmed',
                  independent_composition_proven=False)
    (out/'sonuc.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


@torch.no_grad()
def make():
    torch.set_num_threads(2)
    info = yaml.safe_load((EXP/'config_resolved.yaml').read_text(encoding='utf-8'))
    model, state = load_pilot_model(EXP/'checkpoints/best.pt')
    cfg, pilot = state['config'], state['pilot']
    current_hash = hashlib.sha256(Path(pilot['baseline']).read_bytes()).hexdigest()
    if current_hash != state['baseline_sha256']:
        raise ValueError('frozen baseline checkpoint changed')
    del state
    renderer = TokenRenderer(cfg['renderer_checkpoint'], 'cuda', batch=1)
    vocos = VocosVocoder(device='cuda')
    audio = yaml.safe_load(Path('configs/data.yaml').read_text())['audio']
    out = EXP/'dinleme'
    page = out/'sayfa'
    (page/'audio').mkdir(parents=True, exist_ok=True)
    provenance = dict(adapter_sha256=hashlib.sha256((EXP/'checkpoints/best.pt').read_bytes()).hexdigest(),
                      baseline_sha256=current_hash, validation_tracks=info['validation_tracks'],
                      schema_sha256=hashlib.sha256((Path(pilot['guide_dir'])/'schema.json').read_bytes()).hexdigest(),
                      cfg_scale=3., temperature=1., top_k=250, seconds=10, seed=19)
    provenance_path = out/'generation_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError('existing listening clips belong to a different model or generation setup')
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    picked = list(info['validation_tracks'])
    rng = random.Random(19)
    rng.shuffle(picked)
    frames = round(10*FRAME_RATE)
    items, key = [], {}
    measure_path = out/'destek_olcumleri.json'
    measures = json.loads(measure_path.read_text()) if measure_path.exists() else []
    for n, row in enumerate(picked, 1):
        group = f'grup{n:02d}'
        guide = np.load(Path(pilot['guide_dir'])/f"{row['track_id']}.npy").astype(np.float32)[:frames]
        real = np.load(Path(cfg['data']['token_dir'])/f"{row['track_id']}.npy").astype(np.int64)[:, :frames]
        if guide.shape != (frames, 13) or real.shape[1] != frames:
            raise ValueError('short reference track')
        tags = tag_ids([f"genre:{row['style']}"], cfg['tag_vocab'], cfg['data']['max_tags']).to('cuda')
        condition = torch.from_numpy(guide)[None].to('cuda')
        order = ['real', 'baseline', 'guided']
        rng.shuffle(order)
        clips = []
        for letter, version in zip('XYZ', order):
            clip_id = f'{group}_{letter}'
            target = page/'audio'/f'{clip_id}.wav'
            meta = dict(group=group, version=version, style=row['style'], track_id=row['track_id'], seed=n,
                        frames=frames, source_start=0, acoustic_teacher_forcing=False)
            key[clip_id] = meta
            clips.append(dict(letter=letter, file=f'audio/{clip_id}.wav'))
            token_path = out/f'{clip_id}_tokens.npy'
            if target.exists() and token_path.exists():
                print(f'{clip_id} cached', flush=True)
                continue
            tokens = torch.from_numpy(real).to('cuda') if version == 'real' else generate_guided(
                model, tags, condition, seed=n, use_guide=version == 'guided', window=pilot['window'])[0]
            np.save(token_path, tokens.cpu().numpy().astype(np.uint16))
            wave = loudness_match(vocos(renderer.render(tokens, 'renderer', seed=0)), 22050)
            sf.write(target, wave, 22050, subtype='PCM_16')
            extracted = chroma_guide(wave, audio)
            count = min(len(guide), len(extracted))
            a, b = guide[:count, :12], extracted[:count, :12]
            similarity = (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1), 1e-8)
            measures.append(dict(id=clip_id, **meta, chroma_cosine=float(similarity.mean())))
            (out/'destek_olcumleri.json').write_text(json.dumps(measures, indent=2), encoding='utf-8')
            print(f'CLIP {n}/{len(picked)} {version} ready', flush=True)
        items.append(dict(id=group, style=row['style'], clips=clips))
        (out/'cevap_anahtari.json').write_text(json.dumps(key, indent=2), encoding='utf-8')
    html = PAGE.replace('__ITEMS__', json.dumps(items, ensure_ascii=False)).replace('coarse-level-test', 'chroma-pilot-v1')
    start, end = html.index('<p class="meta">'), html.index('<main id="list">')
    html = html[:start]+'''<p>Her grupta gerçek token'lardan yeniden oluşturulmuş bir referans,
    mevcut modelin üretimi ve kroma rehberiyle koşullanan modelin üretimi var; X/Y/Z sırası karıştırıldı.
    Üretimlerde gerçek ses token'ları verilmedi. Rehberli üretime referansın tüm kesit boyunca kroma bilgisi verildi;
    bu, yalnız türden besteleme testi değildir.</p>
    <p>Melodi ne kadar duyuluyor? 1 = yok, 3 = parça parça, 5 = net ve takip edilebilir.
    Ses kalitesinden ayrı değerlendir. Cevaplar otomatik kaydedilir.</p>'''+html[end:]
    (page/'index.html.tmp').write_text(html, encoding='utf-8')
    os.replace(page/'index.html.tmp', page/'index.html')
    (out/'hazir.json').write_text(json.dumps(dict(groups=len(items), clips=len(key), ready=True)), encoding='utf-8')
    print(f'LISTENING READY: {page}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analyse', action='store_true')
    args = p.parse_args()
    analyse() if args.analyse else make()
