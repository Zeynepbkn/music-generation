"""Render note-guide controls on the two excerpts held out from adapter training."""
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch

from src.data.note_extraction import synthesize
from src.data.token_dataset import FRAME_RATE
from src.eval.coarse_level_test import PAGE
from src.generate.render import TokenRenderer, VocosVocoder
from src.models.guided_transformer import generate_guided
from src.train.train_note_pilot import BASE, DATA, HOLDOUT, OUT, excerpt, file_hash, load_model


def listening_level(wav, rate, target=-16.):
    """Match playback loudness while letting isolated peaks pass through a soft limiter."""
    meter = pyln.Meter(rate)
    loudness = meter.integrated_loudness(wav)
    if not np.isfinite(loudness):
        raise ValueError('Cannot normalize silent audio')
    gain = 10 ** ((target - loudness) / 20)
    knee, ceiling = .65, .95
    for _ in range(6):
        scaled = wav * gain
        magnitude = np.abs(scaled)
        excess = np.maximum(magnitude - knee, 0.)
        limited = np.sign(scaled) * (np.minimum(magnitude, knee) + (ceiling - knee) *
                                      np.tanh(excess / (ceiling - knee)))
        error = target - meter.integrated_loudness(limited)
        if abs(error) < .15:
            break
        gain *= 10 ** (error / 20)
    return limited


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    checkpoint = OUT / 'adapter.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    manifest_path = DATA / 'manifest.json'
    if (file_hash(BASE) != config['baseline_sha256'] or file_hash(manifest_path) != config['manifest_sha256']):
        raise ValueError('Baseline checkpoint or excerpt manifest changed since training')
    device = torch.device('cuda')
    model, cfg = load_model(device)
    model.guide_adapter.load_state_dict(state['adapter'])
    renderer = TokenRenderer(cfg['renderer_checkpoint'], device, batch=1)
    vocos = VocosVocoder(device=device)
    records = {r['id']: r for r in json.loads(manifest_path.read_text(encoding='utf-8'))['clips']}
    examples = {key: excerpt(records[key], cfg, device) for key in HOLDOUT}
    folder = OUT / 'dinleme'
    page = folder / 'sayfa'
    audio = page / 'audio'
    audio.mkdir(parents=True, exist_ok=True)
    rng = random.Random(23)
    items, key = [], {}
    for number, clip in enumerate(HOLDOUT, 1):
        group = f'grup{number:02d}'
        tokens, guide, tags = examples[clip]
        other_id = next(k for k in HOLDOUT if k != clip)
        other = examples[other_id][1]
        frames = tokens.shape[1]
        sample_rate = 22050
        cue = synthesize(records[clip]['events'], frames * 1024, sample_rate)
        sf.write(audio / (group + '_rehber.wav'), listening_level(cue, sample_rate), sample_rate, subtype='PCM_16')
        versions = [('matched', guide), ('different', other), ('no_guide', guide)]
        rng.shuffle(versions)
        clips = []
        for letter, (version, condition) in zip('XYZ', versions):
            clip_id = f'{group}_{letter}'
            generated = generate_guided(model, tags, condition, seed=number,
                                        total_seconds=frames / FRAME_RATE, use_guide=version != 'no_guide')[0]
            if generated.shape != tokens.shape or not bool(((generated >= 0) & (generated < model.size)).all()):
                raise ValueError('Generated token range or length is invalid')
            np.save(folder / f'{clip_id}_tokens.npy', generated.cpu().numpy().astype(np.uint16))
            wav = vocos(renderer.render(generated, 'renderer', seed=0))
            if not np.isfinite(wav).all() or len(wav) == 0 or not np.any(wav):
                raise ValueError(f'Invalid rendered audio for {clip_id}')
            path = f'audio/{clip_id}.wav'
            sf.write(page / path, listening_level(wav, sample_rate), sample_rate, subtype='PCM_16')
            clips.append(dict(letter=letter, file=path + '?level=2'))
            key[clip_id] = dict(version=version, source=clip,
                                conditioning_source={'matched': clip, 'different': other_id, 'no_guide': None}[version],
                                seed=number)
            print(f'{group} {version} ready', flush=True)
        items.append(dict(id=group, style={'newage': 'New age', 'soundtrack': 'Film müziği'}[records[clip]['style']],
                          clips=clips, cue=f'audio/{group}_rehber.wav?level=2'))
    html = PAGE.replace('__ITEMS__', json.dumps(items, ensure_ascii=False)).replace('Melodi Testi', 'Nota rehberine uyum')
    html = html.replace('coarse-level-test', 'note-pilot-' + hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:12])
    start = html.index('<p class="meta">')
    end = html.index('<main id="list">', start)
    html = html[:start] + ('<p>Her grubun önce nota rehberini dinle. Ardından X, Y ve Z seslerinin rehberdeki '
                           'nota hareketini ve ritmi ne kadar takip ettiğini puanla. '
                           '1 = takip etmiyor, 3 = kısmen, 5 = belirgin şekilde takip ediyor. '
                           'Puanlar otomatik kaydedilir.</p>\n') + html[end:]
    html = html.replace('h.textContent = it.id + " · " + it.style; list.appendChild(h);',
                        'h.textContent = it.id + " · " + it.style; list.appendChild(h);\n'
                        '  const label = document.createElement("p"); label.textContent = "Nota rehberi";\n'
                        '  const cue = document.createElement("audio"); cue.controls = true; cue.preload = "none";\n'
                        '  cue.src = it.cue; list.append(label, cue);')
    html = html.replace('q.append("Melodi: ")', 'q.append("Rehbere uyum ")')
    (folder / 'cevap_anahtari.json').write_text(json.dumps(key, indent=2), encoding='utf-8')
    (page / 'index.html.tmp').write_text(html, encoding='utf-8')
    (page / 'index.html.tmp').replace(page / 'index.html')
    print(f'Listening page ready: {page}', flush=True)


if __name__ == '__main__':
    main()
