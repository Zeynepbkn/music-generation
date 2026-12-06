"""Compare pitched note transcriptions of the same eight reviewed excerpts."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.deps/basic_pitch'))
sys.path.insert(0, str(ROOT / '.deps/yourmt3'))
os.environ.setdefault('MT3_CHECKPOINT_DIR', str(ROOT / '.mt3_checkpoints'))

import numpy as np
import soundfile as sf

from src.data.note_extraction import synthesize
from src.eval.note_pilot_listening import listening_level

SOURCE = ROOT / 'experiments/basic_pitch_secilen36'
OUT = ROOT / 'experiments/yourmt3_karsilastirma'
PAGE = OUT / 'sayfa'


def midi_events(midi, duration):
    import pretty_midi

    buffer = io.BytesIO()
    midi.save(file=buffer)
    buffer.seek(0)
    parsed = pretty_midi.PrettyMIDI(buffer)
    events = [dict(start=max(0., note.start), end=min(duration, note.end), midi=note.pitch,
                   program=track.program)
              for track in parsed.instruments if not track.is_drum for note in track.notes
              if min(duration, note.end) > max(0., note.start)]
    return events


def render_notes(events, wave, rate):
    # Both systems are played with a common fixed timbre and note amplitude.
    if not events:
        return np.zeros_like(wave)
    return listening_level(synthesize(events, len(wave), rate), rate)


def analyse():
    key = json.loads((OUT / 'cevap_anahtari.json').read_text(encoding='utf-8'))
    groups = {clip.rsplit('_', 1)[0] for clip in key}
    questions = ('melodi', 'zamanlama', 'eslik')
    expected = {f'{group}_{question}' for group in groups for question in questions}
    totals = {question: Counter() for question in questions}
    answers = {}
    with (OUT / 'puanlar.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            item, choice = row['id'], row['choice']
            if item not in expected or item in answers:
                raise ValueError('Unexpected or repeated item in listening review')
            group, question = item.rsplit('_', 1)
            if choice in ('A', 'B'):
                choice = key[f'{group}_{choice}']
            elif choice not in ('', 'esit', 'ikisi_de_zayif', 'emin_degilim'):
                raise ValueError('Unexpected listening response')
            answers[item] = choice
            if choice:
                totals[question][choice] += 1
    result = dict(answered=sum(bool(v) for v in answers.values()), total=len(expected),
                  preferences=totals, answers=answers)
    output = json.dumps(result, ensure_ascii=False, indent=2)
    (OUT / 'inceleme_sonucu.json').write_text(output, encoding='utf-8')
    print(output)


def main():
    import torch
    from mt3_infer import load_model, get_model_info, __version__

    queue = json.loads((SOURCE / 'review_queue.json').read_text(encoding='utf-8'))
    if len(queue) != 8:
        raise ValueError('Expected the previously reviewed eight-genre set')
    manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf-8'))
    clips = {r['id']: r for r in manifest['clips']}
    folder = PAGE / 'audio'
    folder.mkdir(parents=True, exist_ok=True)
    midi_folder = OUT / 'midi'
    midi_folder.mkdir(exist_ok=True)
    model = load_model('yourmt3', device='cuda' if torch.cuda.is_available() else 'cpu', auto_download=False)
    rng = random.Random(45)
    items, reports, answer_key = [], [], {}
    for index, selected in enumerate(queue, 1):
        clip = clips[selected['id']]
        original = ROOT / clip['source']['audio_file']
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        if digest != clip['source_audio_sha256']:
            raise ValueError(f'Source audio changed for {selected["id"]}')
        waveform, rate = sf.read(original, dtype='float32')
        duration = len(waveform) / rate
        midi = model.transcribe(waveform, sr=rate)
        yourmt3 = midi_events(midi, duration)
        midi.save(str(midi_folder / f'{selected["id"]}.mid'))
        group = f'grup{index:02d}'
        ref = f'audio/{group}_orijinal.wav'
        shutil.copyfile(original, PAGE / ref)
        both = [('Basic Pitch', clip['events']), ('YourMT3+', yourmt3)]
        rng.shuffle(both)
        outputs = []
        for letter, (method, events) in zip('AB', both):
            filename = f'audio/{group}_{letter}.wav'
            sf.write(PAGE / filename, render_notes(events, waveform, rate), rate, subtype='PCM_16')
            outputs.append(dict(letter=letter, file=filename))
            answer_key[f'{group}_{letter}'] = method
        items.append(dict(id=group, style=selected['style'], original=ref, outputs=outputs))
        reports.append(dict(group=group, source_id=selected['id'], source_sha256=digest,
                            basic_pitch_notes=len(clip['events']), yourmt3_notes=len(yourmt3),
                            yourmt3_programs=sorted({e['program'] for e in yourmt3})))
        print(f'{index}/8 {selected["style"]}: {len(clip["events"])} vs {len(yourmt3)} notes', flush=True)
    info = dict(package_version=__version__, model=get_model_info('yourmt3'), clips=reports,
                drum_events_excluded=True, pitched_tracks_combined=True)
    (OUT / 'results.json').write_text(json.dumps(info, indent=2, default=str), encoding='utf-8')
    (OUT / 'cevap_anahtari.json').write_text(json.dumps(answer_key, indent=2), encoding='utf-8')
    (PAGE / 'index.html.tmp').write_text(TEMPLATE.replace('__ITEMS__', json.dumps(items, ensure_ascii=False)),
                                         encoding='utf-8')
    (PAGE / 'index.html.tmp').replace(PAGE / 'index.html')


TEMPLATE = r'''<!doctype html>
<html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nota çıkarımı karşılaştırması</title>
<style>
body { max-width: 820px; margin: auto; padding: 24px; font: 17px/1.5 system-ui; color: #20272a; background: #f6f7f4 }
header { position: sticky; top: 0; background: #f6f7f4; padding: 10px 0; border-bottom: 1px solid #ccc }
h1 { font-size: 25px; margin: 0 } h2 { font-size: 20px }
section { background: white; padding: 18px; border: 1px solid #ddd; margin: 20px 0; border-radius: 10px }
audio { display: block; width: 100%; margin-bottom: 10px }
fieldset { border: 0; margin: 12px 0; padding: 0 } label { display: inline-block; margin-right: 15px }
</style>
<header><h1>Nota çıkarımı karşılaştırması</h1><span id="status"></span></header>
<p>Orijinali dinle, sonra A ve B’de nota hareketini karşılaştır. İki çıkarım da aynı basit tınıyla çalınıyor.
Çıktılar birden fazla enstrümanın notalarını içerebilir. Yöntemlerin sırası gruplar arasında değişebilir.</p>
<main id="list"></main>
<script>
const items = __ITEMS__;
const key = 'yourmt3-comparison-v1';
const questions = [['melodi', 'Ana melodiyi hangisi daha iyi takip ediyor?'],
                   ['zamanlama', 'Notalar hangisinde daha doğru zamanda geliyor?'],
                   ['eslik', 'Hangisinde fazladan eşlik notaları daha az?']];
const choices = [['A', 'A'], ['B', 'B'], ['esit', 'Benzer'], ['ikisi_de_zayif', 'İkisi de zayıf'], ['emin_degilim', 'Emin değilim']];
let saved = {};
try { saved = JSON.parse(localStorage.getItem(key)) || {}; } catch (_) {}
let timer;
function save() {
  try { localStorage.setItem(key, JSON.stringify(saved)); } catch (_) {}
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const status = document.getElementById('status');
    const rows = items.flatMap(it => questions.map(([q]) => `${it.id}_${q},${saved[it.id + '_' + q] || ''}`));
    try {
      const response = await fetch('kaydet', {method: 'POST', body: 'id,choice\n' + rows.join('\n') + '\n'});
      if (!response.ok) throw new Error('save');
      status.textContent = `${rows.filter(row => !row.endsWith(',')).length}/${rows.length} yanıt kaydedildi`;
    } catch (_) { status.textContent = 'Sunucuya kaydedilemedi'; }
  }, 250);
}
const list = document.getElementById('list');
for (const it of items) {
  const box = document.createElement('section');
  const title = document.createElement('h2'); title.textContent = it.style; box.append(title);
  for (const [name, path] of [['Orijinal', it.original], ...it.outputs.map(x => [x.letter, x.file])]) {
    const label = document.createElement('div'); label.textContent = name;
    const player = document.createElement('audio'); player.controls = true; player.preload = 'none'; player.src = path;
    player.addEventListener('play', () => document.querySelectorAll('audio').forEach(a => { if (a !== player) a.pause(); }));
    box.append(label, player);
  }
  for (const [id, title] of questions) {
    const name = it.id + '_' + id;
    const field = document.createElement('fieldset'); const legend = document.createElement('legend');
    legend.textContent = title; field.append(legend);
    for (const [value, text] of choices) {
      const label = document.createElement('label'), input = document.createElement('input');
      input.type = 'radio'; input.name = name; input.checked = saved[name] === value;
      input.addEventListener('change', () => { saved[name] = value; save(); });
      label.append(input, ' ' + text); field.append(label);
    }
    box.append(field);
  }
  list.append(box);
}
save();
</script></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyse', action='store_true')
    arguments = parser.parse_args()
    analyse() if arguments.analyse else main()
