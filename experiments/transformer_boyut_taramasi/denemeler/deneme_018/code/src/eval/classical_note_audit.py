"""Five classical train excerpts: original, pYIN note sonification, plot and human acceptance.

No neural transcription weights, source separation, model training or automatic label acceptance.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.note_extraction import extract, synthesize, note_name, RATE, HOP, FRAME, MIN_VOICING, MIN_NOTE_SECONDS
from src.data.chroma_guides import check_mel_alignment
from src.data.mel_dataset import load_split
from src.data.preprocess import load_clean
from src.data.token_dataset import FRAME_RATE
from src.eval.vocoder_comparison import loudness_match

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import yaml

EXP = Path('experiments/klasik_nota_rehberi_kontrolu')
LABELS = dict(flute='Flüt', violin='Keman', classicalguitar='Klasik gitar', oboe='Obua',
              cello='Viyolonsel', clarinet='Klarnet', piano='Piyano')


def candidates(rows):
    priority = dict(flute=0, oboe=1, violin=2, cello=3, clarinet=4, classicalguitar=5, piano=6)
    eligible = []
    for row in rows:
        tags = row['tags'].split('|')
        instruments = [t.split(':', 1)[1] for t in tags if t.startswith('instrument:')]
        if (row['style'] == 'classical' and len(instruments) == 1 and instruments[0] in priority
                and not {'genre:orchestral', 'genre:symphonic', 'instrument:orchestra'} & set(tags)):
            eligible.append((priority[instruments[0]], row['track_id'], row, instruments[0]))
    selected = sorted(eligible)[:5]
    if len(selected) != 5:
        raise ValueError('not enough metadata candidates; do not silently use other splits')
    return [(row, instrument) for _, _, row, instrument in selected]


def plot_pitch(pitch, events, path):
    raw = 69+12*np.log2(pitch['f0']/440.)
    fig, axes = plt.subplots(2, 1, figsize=(12, 4), sharex=True, gridspec_kw={'height_ratios':[3,1]})
    axes[0].plot(pitch['times'], raw, color='#939ca5', linewidth=1, label='pYIN tahmini')
    for i, event in enumerate(events):
        axes[0].plot([event['start'], event['end']], [event['midi']]*2, color='#087e8b', linewidth=3,
                     label='Çıkarılan nota' if i == 0 else None)
    finite = raw[np.isfinite(raw)]
    low, high = (int(np.floor(finite.min()))-1, int(np.ceil(finite.max()))+1) if len(finite) else (60, 84)
    ticks = list(range(low, high+1, max(1, (high-low)//12)))
    axes[0].set_yticks(ticks, [note_name(t) for t in ticks])
    axes[0].set_ylabel('Perde / oktav')
    axes[0].set_title('Algoritma tahmini: ana melodi olduğu henüz doğrulanmadı')
    axes[0].legend(loc='upper right')
    axes[1].plot(pitch['times'], pitch['voicing_probability'], color='#b46a22', linewidth=1)
    axes[1].axhline(MIN_VOICING, color='#333', linestyle='--', linewidth=1)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel('Seslilik olasılığı')
    axes[1].set_xlabel('Kesit içindeki zaman (saniye)')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, format='svg')
    fig.savefig(path.with_suffix('.png'), dpi=130)
    plt.close(fig)


def analyse():
    setup = json.loads((EXP/'setup.json').read_text(encoding='utf-8'))
    expected = {r['id'] for r in setup['clips']}
    with (EXP/'inceleme.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    answers = {}
    for row in rows:
        if row['id'] not in expected or row['id'] in answers:
            raise ValueError('unknown or duplicated excerpt ID')
        if row['choice'] not in ('uygun', 'duzeltme', 'uygun_degil'):
            raise ValueError('review all five excerpts first')
        answers[row['id']] = row['choice']
    if set(answers) != expected:
        raise ValueError('incomplete reviews')
    result = dict(accepted=[i for i,v in answers.items() if v == 'uygun'],
                  needs_correction=[i for i,v in answers.items() if v == 'duzeltme'],
                  rejected=[i for i,v in answers.items() if v == 'uygun_degil'],
                  training_started=False, ground_truth_note_accuracy_measured=False)
    (EXP/'inceleme_sonucu.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def make():
    page = EXP/'sayfa'
    for folder in (page/'audio', page/'notes', page/'plots'):
        folder.mkdir(parents=True, exist_ok=True)
    audio = yaml.safe_load(Path('configs/data.yaml').read_text(encoding='utf-8'))['audio']
    selected = candidates(load_split('data/manifests/tracks.csv', 'train'))
    log = (EXP/'uretim.log').open('a', encoding='utf-8')
    def say(text):
        line = time.strftime('%H:%M:%S ')+text
        print(line, flush=True)
        log.write(line+'\n')
        log.flush()
    spec = dict(version=1, method='pYIN', rate=RATE, hop=HOP, frame=FRAME, resolution=.2,
                fmin='C2', fmax='C7', voicing_threshold=MIN_VOICING, min_note_seconds=MIN_NOTE_SECONDS,
                source_split='train', source_style='classical', selection='metadata only, not verified solo',
                selected_ids=[r['track_id'] for r,_ in selected],
                extractor_sha256=hashlib.sha256(Path('src/data/note_extraction.py').read_bytes()).hexdigest())
    spec_path = EXP/'spec.json'
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError('setup changed; use another experiment folder to preserve existing reviews')
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf-8')
    clips = []
    samples = round(12*FRAME_RATE)*1024
    for n, (row, instrument) in enumerate(selected, 1):
        clip = f'klasik_{n:02d}'
        say(f'EXTRACT {n}/5 {row["track_id"]} {instrument}')
        clean, _ = load_clean(row['path'], audio)
        if clean is None or len(clean) < samples:
            raise ValueError('short candidate; no automatic substitution')
        mel = np.load(Path(audio['mel_dir'])/f"{row['track_id']}.npy", mmap_mode='r')
        alignment = check_mel_alignment(clean, mel, audio)
        first = max(0, (len(clean)-samples)//(2*1024))*1024
        wave = clean[first:first+samples]
        events, pitch = extract(wave, audio['sample_rate'])
        note_wave = synthesize(events, len(wave), audio['sample_rate'])
        original = loudness_match(wave, audio['sample_rate'])
        note_wave = loudness_match(note_wave, audio['sample_rate']) if events else note_wave
        overlay = .5*original+.5*note_wave
        for suffix, value in (('original', original), ('notes', note_wave), ('overlay', overlay)):
            sf.write(page/'audio'/f'{clip}_{suffix}.wav', value, audio['sample_rate'], subtype='PCM_16')
        np.savez_compressed(page/'notes'/f'{clip}_pitch.npz', **pitch)
        duration = len(wave)/audio['sample_rate']
        start = first/audio['sample_rate']
        note_rows = [dict(**e, clean_source_start=round(start+e['start'], 6),
                          clean_source_end=round(start+e['end'], 6), human_verified=False) for e in events]
        unknown, cursor = [], 0.
        for event in events:
            if event['start'] > cursor:
                unknown.append(dict(start=cursor, end=event['start'], label='unknown'))
            cursor = event['end']
        if cursor < duration:
            unknown.append(dict(start=cursor, end=duration, label='unknown'))
        meta = dict(id=clip, track_id=row['track_id'], source_path=row['path'], tags=row['tags'],
                    source_split=row['split'], instrument=instrument, clean_start_seconds=start,
                    start_token=first//1024, duration=duration, mel_alignment_db=alignment,
                    excerpt_sha256=hashlib.sha256(wave.tobytes()).hexdigest(),
                    notes=len(events), voiced_fraction=float(np.mean(pitch['voiced'])),
                    retained_note_seconds=float(sum(e['end']-e['start'] for e in events)),
                    mean_voicing_probability=float(np.mean(pitch['voicing_probability'])),
                    human_verified=False, transcription_accuracy_unknown=True)
        (page/'notes'/f'{clip}.json').write_text(json.dumps(dict(metadata=meta, events=note_rows, unlabelled_intervals=unknown),
                                                         ensure_ascii=False, indent=2), encoding='utf-8')
        with (page/'notes'/f'{clip}.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['start','end','midi','note','voicing_probability',
                                                'clean_source_start','clean_source_end','human_verified'])
            writer.writeheader()
            writer.writerows(note_rows)
        plot_pitch(pitch, events, page/'plots'/f'{clip}.svg')
        clips.append(meta)
        say(f'READY {clip}: {len(events)} notes, voiced={meta["voiced_fraction"]:.2f}; correctness needs human review')
    setup = dict(spec=spec, clips=clips, training_started=False)
    (EXP/'setup.json').write_text(json.dumps(setup, ensure_ascii=False, indent=2), encoding='utf-8')
    body = []
    for c in clips:
        clip = c['id']
        body.append(f'<section><h2>{clip} · {html.escape(LABELS[c["instrument"]])}</h2>'
                    f'<p class="meta">{html.escape(c["track_id"])} · {c["duration"]:.1f} sn · '
                    f'{c["notes"]} tahmini nota · kesitin %{100*c["retained_note_seconds"]/c["duration"]:.0f} kadarı çıkarıldı. '
                    'Enstrüman bilgisi metadata etiketidir; solo olduğu doğrulanmadı.</p>')
        if not c['notes']:
            body.append('<p><b>Bu kesitte seçilen güven eşiğini geçen nota çıkarılamadı.</b> Nota sesi bu nedenle sessizdir; '
                        'bu kayıt mevcut yöntemle eğitim etiketi olarak kullanılamaz.</p>')
        for suffix, title in (('original','1. Orijinal kesit'), ('notes','2. Çıkarılan notalar — basit tını'),
                              ('overlay','3. Orijinal + nota çizgisi birlikte')):
            body.append(f'<p>{title}</p><audio controls preload="none" src="audio/{clip}_{suffix}.wav"></audio>')
        body.append(f'<details><summary>Perde grafiği ve nota dosyaları</summary>'
                    f'<img src="plots/{clip}.svg" alt="Tahmin edilen perde ve nota zamanları">'
                    f'<p><a href="notes/{clip}.csv" download>Nota CSV</a> · '
                    f'<a href="notes/{clip}.json" download>Nota JSON</a></p></details>'
                    f'<div class="review" data-id="{clip}"></div></section>')
    storage_key = hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()[:16]
    template = r'''<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Klasik nota çıkarımı kontrolü</title>
<style>body{max-width:900px;margin:auto;padding:20px;font:17px/1.6 system-ui;background:#f5f5f2;color:#20252b}
header{position:sticky;top:0;background:#f5f5f2;padding:10px 0;border-bottom:1px solid #bbb}h1{font-size:24px;margin:0}
section{background:white;border:1px solid #ddd;padding:20px;border-radius:12px;margin:24px 0}h2{font-size:21px}
audio,img{width:100%}.meta{color:#56616c;font-size:14px}label{display:inline-block;margin:8px 18px 8px 0}</style></head>
<body><header><h1>Klasik: çıkarılan nota çizgisi doğru mu?</h1><span id="status"></span></header>
<p>Bu sesler yeni besteler değildir. Eğitim kayıtlarından çıkarılan tahmini notaları denetliyoruz.
Önce orijinali, ardından basit tınıyla çalınmış notaları dinle. Ses rengi değişir; <b>nota yönü, oktav, ritim ve
susların orijinaldeki ana melodiyi takip edip etmediğine</b> odaklan. Birlikte çalma seçeneği karşılaştırmaya yardımcı olur.</p>
<p>Algoritma bası veya eşliği takip edebilir. Seslilik olasılığı, notanın doğru olduğunun güvencesi değildir.
Şüpheli çizgiyi “Düzeltilmeli” veya “Uygun değil” olarak işaretle. Puanlar proje klasörüne kaydedilir.</p>
<p><b>Nota sesindeki boşluklar doğrulanmış sus değildir.</b> Algoritmanın emin olamadığı yerler de sessiz bırakılır;
bu aralıklar veri dosyasında “bilinmiyor” olarak işaretlenir.</p>
__BODY__<script>
const IDS=__IDS__, KEY="classical-note-review-__KEY__";
let answers={};try{answers=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
function csv(){return 'id,choice\n'+IDS.map(id=>id+','+(answers[id]||'')).join('\n')+'\n'}
let timer;
function save(){localStorage.setItem(KEY,JSON.stringify(answers));clearTimeout(timer);timer=setTimeout(()=>{
fetch('kaydet',{method:'POST',headers:{'Content-Type':'text/csv'},body:csv()})
.then(r=>document.getElementById('status').textContent=IDS.filter(id=>answers[id]).length+'/5 değerlendirildi · '+(r.ok?'kaydedildi':'kayıt başarısız'))
.catch(()=>document.getElementById('status').textContent='Sunucuya kayıt yapılamadı');},300)}
document.querySelectorAll('.review').forEach(box=>{
const id=box.dataset.id;
for(const [value,title] of [['uygun','Ana melodiyi takip ediyor'],['duzeltme','Düzeltilmeli / emin değilim'],['uygun_degil','Uygun değil']]){
const label=document.createElement('label'),input=document.createElement('input');input.type='radio';input.name=id;input.value=value;
input.checked=answers[id]===value;input.onchange=()=>{answers[id]=value;save()};label.append(input,' '+title);box.append(label)}});
document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',()=>document.querySelectorAll('audio').forEach(b=>{if(a!==b)b.pause()})));
save();</script></body></html>'''
    document = template.replace('__BODY__', ''.join(body)).replace('__IDS__',json.dumps([c['id'] for c in clips])).replace('__KEY__',storage_key)
    (page/'index.html.tmp').write_text(document, encoding='utf-8')
    os.replace(page/'index.html.tmp', page/'index.html')
    (EXP/'hazir.json').write_text(json.dumps(dict(clips=5, audio_files=15, ready=True, training_started=False)))
    say('READY: five excerpts, fifteen audio files; no model training started')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyse', action='store_true')
    args = parser.parse_args()
    analyse() if args.analyse else make()
