"""Does the best pitch-augmented Transformer continue a real five-second beginning?

Exploratory, no training, no sampling sweep. The scored continuation EXCLUDES the copied beginning.
The full prompt + continuation is also supplied with an explicit label for inspecting the transition.
"""
import json
from pathlib import Path
import random
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.token_dataset import delayed_window
from src.eval.coarse_level_test import PAGE
from src.eval.vocoder_comparison import loudness_match
from src.generate.render import TokenRenderer, VocosVocoder
from src.models.transformer import MusicTransformer, generate
from src.train.train_transformer import tag_ids


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    run = Path('experiments/transformer_style10_ton_kaydirma')
    out = run / 'devam_teshis'
    page = out / 'sayfa'
    audio_dir = page / 'audio'
    audio_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(run / 'checkpoints/best.pt', map_location='cpu', weights_only=False)
    cfg = state['config']
    model = MusicTransformer(cfg['model'], len(cfg['tag_vocab'])).to('cuda').eval()
    model.load_state_dict(state['model'])
    print(f'Loaded best checkpoint: step {state["step"]}, loss {state["best"]}', flush=True)
    del state
    renderer = TokenRenderer(cfg['renderer_checkpoint'], 'cuda', batch=1)
    vocos = VocosVocoder(device='cuda')
    previous_key = json.loads((run / 'melodi_teshis/cevap_anahtari.json').read_text(encoding='utf-8'))
    rng = random.Random(41)
    items, key, details = [], {}, []
    for i, style in enumerate(('jazz', 'ambient', 'electronic', 'classical'), 1):
        reference = next(v for v in previous_key.values() if v['style'] == style)
        free_path = run / 'samples/step_0100000' / f'{style}_tokens.npy'
        free = np.load(free_path).astype(np.int64)
        frames = free.shape[1]
        prompt_frames = 108
        total = prompt_frames + frames
        real_path = Path(cfg['data']['token_dir']) / f"{reference['track_id']}.npy"
        all_real = np.load(real_path).astype(np.int64)
        start = min(reference['start_token'], all_real.shape[1] - total)
        real = torch.from_numpy(all_real[:, start:start + total]).to('cuda')
        tags = tag_ids([f'genre:{style}'], cfg['tag_vocab'], cfg['data']['max_tags']).to('cuda')
        if i == 1:
            stream = torch.from_numpy(delayed_window(real.cpu().numpy(), 0, 64, model.size, model.size + 1))[None].to('cuda')
            seconds = torch.tensor([[0., 180.]], device='cuda')
            full_logits = model(stream, tags, seconds)
            errors = [float((model(stream[:, :, :n], tags, seconds)[:, :, -1] - full_logits[:, :, n - 1]).abs().max())
                      for n in (1, 4, 16, 32)]
            parity_error = max(errors)
            if parity_error > 0.001:
                raise RuntimeError(f'Checkpoint causal parity error: {parity_error}')
            print(f'Actual checkpoint parallel/sequential logit max difference: {parity_error:.8g}', flush=True)
        generated = generate(model, tags, total, 3., 1., 250, torch.Generator(device='cuda').manual_seed(0),
                             total_seconds=180., prefix=real[None, :, :prompt_frames])[0]
        assert torch.equal(generated[:, :prompt_frames], real[:, :prompt_frames])
        np.save(out / f'{style}_prompted_tokens.npy', generated.cpu().numpy())
        print(f'{style}: continuation generated; rendering', flush=True)
        cut = prompt_frames * renderer.stride * 256
        full_prompted = vocos(renderer.render(generated, 'renderer', seed=0))
        full_real = vocos(renderer.render(real, 'renderer', seed=0))
        versions = {
            'real_tokens_renderer_vocos': full_real[cut:],
            'free_generation_renderer_vocos': vocos(renderer.render(torch.from_numpy(free).to('cuda'), 'renderer', seed=0)),
            'prompted_continuation_only_renderer_vocos': full_prompted[cut:],
        }
        sf.write(audio_dir / f'{style}_prompt_and_continuation.wav', loudness_match(full_prompted, 22050), 22050, subtype='PCM_16')
        order = list(versions)
        rng.shuffle(order)
        group = f'grup{i:02d}'
        clips = []
        for letter, version in zip('XYZ', order):
            clip_id = f'{group}_{letter}'
            sf.write(audio_dir / f'{clip_id}.wav', loudness_match(versions[version], 22050), 22050, subtype='PCM_16')
            clips.append({'letter': letter, 'file': f'audio/{clip_id}.wav'})
            key[clip_id] = dict(version=version, style=style, track_id=reference['track_id'],
                                start_token=start, prompt_frames=prompt_frames, scored_frames=frames)
        items.append(dict(id=group, style=style, clips=clips))
        details.append(dict(style=style, prompt_seconds=prompt_frames * 1024 / 22050,
                            continuation_seconds=frames * 1024 / 22050))
        print(f'{style}: ready', flush=True)
    html = PAGE.replace('__ITEMS__', json.dumps(items, ensure_ascii=False)).replace('coarse-level-test', 'continuation-diagnosis-v1')
    start = html.index('<p class="meta">')
    end = html.index('<main id="list">', start)
    html = html[:start] + '''<p>Her grupta aynı stilden üç kesit var: gerçek token'lardan yeniden oluşturma,
    modelin sıfırdan üretimi ve gerçek bir başlangıç verildikten sonraki üretimi. Harfler karıştırıldı.
    <b>Puanlanan devam kesitlerinde kopyalanan ilk 5 saniye yoktur.</b> Bunlar aynı beste olmak zorunda değildir.</p>
    <p>Melodi: 1 = yok, 3 = parça parça, 5 = net ve takip edilebilir. Cevaplar otomatik kaydedilir.
    Önce aşağıdaki X/Y/Z kesitlerini puanla. Bu küçük keşif testi, kesin bir başarı değerlendirmesi değildir.</p>
    ''' + html[end:]
    links = '<details><summary>Puanlamadan sonra: başlangıç + devam sesleri (kör değildir)</summary><p>Her sesin ilk yaklaşık 5 saniyesi gerçek parçadan alınmıştır; sonrası model üretimidir.</p>'
    for row in details:
        links += f'<p>{row["style"]}</p><audio controls preload="none" src="audio/{row["style"]}_prompt_and_continuation.wav"></audio>'
    links += '</details>'
    html = html.replace('</main>', '</main>' + links)
    (page / 'index.html').write_text(html, encoding='utf-8')
    (out / 'cevap_anahtari.json').write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'uretim_bilgisi.json').write_text(json.dumps(dict(checkpoint=str(run / 'checkpoints/best.pt'),
        cfg=3., temperature=1., top_k=250, seed=0, timing_total_seconds=180.,
        copied_prefix_excluded_from_ratings=True, actual_checkpoint_parity_max_error=parity_error, clips=details), indent=2), encoding='utf-8')
    print(f'READY: {page}', flush=True)


if __name__ == '__main__':
    main()
