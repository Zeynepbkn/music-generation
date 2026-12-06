"""Pretrained labels for the 36 human-selected training excerpts; no generator training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.data.note_guides import note_activity_arrays
from src.data.note_extraction import note_name,synthesize
from src.data.token_dataset import FRAME_RATE
from src.eval.vocoder_comparison import loudness_match
import numpy as np
import soundfile as sf

SOURCE=Path('experiments/secilen_kayitlar_nota_kontrolu')
COMPARISON=Path('experiments/basic_pitch_iki_kesit')
OUT=Path('experiments/basic_pitch_secilen36')
CACHE=Path('data/cache/basic_pitch_notes_v1')
STYLES=dict(ambient='Ambient',chillout='Chillout',classical='Klasik',easylistening='Hafif müzik',
            electronic='Elektronik',jazz='Caz',lofi='Lo-fi',newage='New age',other='Diğer',soundtrack='Film müziği')


def main():
    from src.data.basic_pitch_backend import load_labeler,transcribe,coverage,provenance
    sources=json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))['clips']
    review=json.loads((COMPARISON/'inceleme_sonucu.json').read_text())
    if review['answered']!=2 or review['follows']!=2:
        raise ValueError('the initial two excerpts have not both passed human line-match review')
    teacher=provenance()
    previous_spec=json.loads((COMPARISON/'provenance.json').read_text())
    if any(previous_spec.get(k)!=v for k,v in teacher.items()):
        raise ValueError('labeler changed since the reviewed comparison')
    spec=dict(teacher=teacher,source_manifest_sha256=hashlib.sha256((SOURCE/'manifest.json').read_bytes()).hexdigest(),
              initial_review_sha256=hashlib.sha256((COMPARISON/'inceleme.csv').read_bytes()).hexdigest(),
              guide_version=1,feature_columns=88,frame_rate=FRAME_RATE)
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    spec_file=CACHE/'spec.json'
    if spec_file.exists() and json.loads(spec_file.read_text())!=spec:
        raise ValueError('this label cache belongs to other sources or another labeler')
    spec_file.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    previous={r['source_id']:r for r in json.loads((COMPARISON/'results.json').read_text())}
    labeler=load_labeler()
    records=[]
    for n,source in enumerate(sources,1):
        clip=source['id']
        original=Path(source['source']['audio_file'])
        digest=hashlib.sha256(original.read_bytes()).hexdigest()
        if digest!=source['source_audio_sha256'] or source['source']['source_split']!='train':
            raise ValueError('reviewed source or split changed')
        record_file=CACHE/(clip+'.json')
        if record_file.exists():
            record=json.loads(record_file.read_text())
            if record['source_audio_sha256']!=digest:
                raise ValueError('cached source mismatch')
            records.append(record)
            print(f'LABELS {n}/{len(sources)} cached',flush=True)
            continue
        wave,rate=sf.read(original,dtype='float32')
        duration=len(wave)/rate
        if rate!=22050 or wave.ndim!=1 or len(wave)%1024:
            raise ValueError('excerpt does not match original token boundaries')
        frames=len(wave)//1024
        first=int(source['source']['start_token'])
        tokens=np.load(Path('data/cache/tokens/vqvae_rvq4_x4_main')/(source['track_id']+'.npy'),mmap_mode='r')
        if first+frames>tokens.shape[1]:
            raise ValueError('excerpt outside the acoustic token timeline')
        print(f'LABEL {n}/{len(sources)} {source["style"]} {source["track_id"]}',flush=True)
        if clip in previous:
            old=previous[clip]
            if old['source_sha256']!=digest:
                raise ValueError('initial comparison source changed')
            events=json.loads((COMPARISON/'sayfa/notes'/(old['id']+'.json')).read_text())['events']
            shutil.copyfile(COMPARISON/'sayfa/notes'/(old['id']+'.mid'),CACHE/(clip+'.mid'))
            shutil.copyfile(COMPARISON/'sayfa/notes'/(old['id']+'_activations.npz'),CACHE/(clip+'_activations.npz'))
        else:
            events,arrays,midi=transcribe(original,labeler,duration)
            for e in events:
                e['note']=note_name(e['midi'])
            np.savez_compressed(CACHE/(clip+'_activations.npz'),**arrays)
            midi.write(str(CACHE/(clip+'.mid')))
        guide=note_activity_arrays(events,frames,FRAME_RATE)
        np.savez_compressed(CACHE/(clip+'_guide.npz'),**guide)
        with (CACHE/(clip+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['start','end','midi','activation_mean','human_verified','note'])
            writer.writeheader()
            writer.writerows(events)
        record=dict(id=clip,style=source['style'],track_id=source['track_id'],source=source['source'],
                    source_audio_sha256=digest,duration=duration,notes=len(events),coverage=coverage(events,duration),
                    source_start_token=first,token_frames=frames,events=events,
                    labeler_pretrained=True,main_melody_separated=False,
                    source_human_selected=True,human_line_match_confirmed=clip in previous,
                    individual_note_accuracy_measured=False,training_started=False)
        record_file.write_text(json.dumps(record,indent=2),encoding='utf-8')
        records.append(record)
        print(f'READY {clip}: {len(events)} notes, coverage {record["coverage"]:.3f}',flush=True)
    (OUT/'manifest.json').write_text(json.dumps(dict(spec=spec,clips=records,training_started=False),indent=2),encoding='utf-8')
    make_review(records,spec)
    summary=dict(sources=len(records),with_notes=sum(r['notes']>0 for r in records),
                 empty=sum(r['notes']==0 for r in records),median_coverage=float(np.median([r['coverage'] for r in records])),
                 human_reviewed_lines=2,all_note_labels_verified=False,training_started=False)
    (OUT/'hazir.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('READY '+json.dumps(summary),flush=True)


def make_review(records,spec):
    page=OUT/'sayfa'
    (page/'audio').mkdir(parents=True,exist_ok=True)
    (page/'notes').mkdir(exist_ok=True)
    # One excerpt in each genre not covered by the two initial examples. This is curation, not a benchmark.
    picked=[]
    for style in STYLES:
        if style in ('newage','soundtrack'):
            continue
        pool=sorted([r for r in records if r['style']==style],key=lambda r:-r['coverage'])
        if pool:
            picked.append(pool[0])
    for r in picked:
        wave,rate=sf.read(r['source']['audio_file'],dtype='float32')
        notes=synthesize(r['events'],len(wave),rate)
        if r['notes']:
            notes=loudness_match(notes,rate)
        for suffix,value in (('original',wave),('notes',notes),('overlay',.5*wave+.5*notes)):
            sf.write(page/'audio'/(r['id']+'_'+suffix+'.wav'),value,rate,subtype='PCM_16')
        shutil.copyfile(CACHE/(r['id']+'.mid'),page/'notes'/(r['id']+'.mid'))
        shutil.copyfile(CACHE/(r['id']+'.csv'),page/'notes'/(r['id']+'.csv'))
    payload=[dict(id=r['id'],style=STYLES[r['style']],notes=r['notes']) for r in picked]
    (OUT/'review_queue.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    template=r'''<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Farklı türlerde yeni nota çıkarımı</title><style>body{max-width:880px;margin:auto;padding:20px;font:17px/1.6 system-ui;background:#f6f6f2;color:#20252b}
header{position:sticky;top:0;background:#f6f6f2;padding:10px 0}h1{font-size:23px;margin:0}h2{font-size:20px}
section{background:white;border:1px solid #ddd;border-radius:12px;margin:24px 0;padding:18px}audio{width:100%}label{display:block;margin:8px 0}</style></head><body>
<header><h1>Nota çıkarımı: farklı türlerde kontrol</h1><span id="status"></span></header>
<p>İlk iki örnekte nota hareketi ve ritmin büyük ölçüde uyduğunu belirttin. Şimdi farklı sekiz türden birer örnek var.
Kaynak müzikleri zaten seçtin; bu kez çıkarılan <b>notaları, ritmi ve oktavları</b> değerlendiriyoruz.</p>
<p>Yeni sesler Basic Pitch'in çok sesli nota tahminleridir; ana melodi ayrıca ayrılmadı. Tını basittir, özgün enstrümanı taklit etmez.
Sesin uzun süre devam etmesi doğru notaları çaldığını göstermez. Eğitim henüz başlamadı.</p><main id="list"></main><script>
const ITEMS=__ITEMS__,KEY='basicpitch-eight-genres-__KEY__';let saved={};try{saved=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
function csv(){return 'id,choice\n'+ITEMS.map(i=>i.id+','+(saved[i.id]||'')).join('\n')+'\n'}
let timer;function save(){localStorage.setItem(KEY,JSON.stringify(saved));clearTimeout(timer);timer=setTimeout(()=>{
fetch('kaydet',{method:'POST',headers:{'Content-Type':'text/csv'},body:csv()}).then(r=>document.getElementById('status').textContent=ITEMS.filter(i=>saved[i.id]).length+'/'+ITEMS.length+' değerlendirildi · '+(r.ok?'kaydedildi':'kayıt başarısız'))
.catch(()=>document.getElementById('status').textContent='Sunucuya kayıt yapılamadı');},300)}
const list=document.getElementById('list');for(const it of ITEMS){const box=document.createElement('section'),h=document.createElement('h2');h.textContent=it.style+' · '+it.id;box.append(h);
for(const [suffix,title] of [['original','1. Orijinal'],['notes','2. Çıkarılan notalar'],['overlay','3. İkisi birlikte (isteğe bağlı)']]){
const p=document.createElement('p'),a=document.createElement('audio');p.textContent=title;a.controls=true;a.preload='none';a.src='audio/'+it.id+'_'+suffix+'.wav';box.append(p,a)}
if(!it.notes){const p=document.createElement('p');p.textContent='Bu kesitte nota çıkarılamadı.';box.append(p)}
for(const [v,t] of [['takip_ediyor','Nota hareketi ve ritim büyük ölçüde uyuyor'],['kismen','Kısmen; eksik veya yanlış notalar var'],['takip_etmiyor','Takip etmiyor']]){
const l=document.createElement('label'),r=document.createElement('input');r.type='radio';r.name=it.id;r.checked=saved[it.id]===v;r.disabled=!it.notes&&v==='takip_ediyor';r.onchange=()=>{saved[it.id]=v;save()};l.append(r,' '+t);box.append(l)}
list.append(box)}document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',()=>document.querySelectorAll('audio').forEach(b=>{if(a!==b)b.pause()})));save();
</script></body></html>'''
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    document=template.replace('__ITEMS__',json.dumps(payload,ensure_ascii=False)).replace('__KEY__',key)
    (page/'index.html').write_text(document,encoding='utf-8')


def analyse():
    queue=json.loads((OUT/'review_queue.json').read_text(encoding='utf-8'))
    expected={r['id'] for r in queue}
    with (OUT/'inceleme.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    choices={}
    for row in rows:
        if row['id'] not in expected or row['id'] in choices:
            raise ValueError('unknown or duplicated line-review ID')
        if row['choice'] not in ('','takip_ediyor','kismen','takip_etmiyor'):
            raise ValueError('unknown review choice')
        choices[row['id']]=row['choice']
    summary=dict(total=len(expected),answered=sum(bool(v) for v in choices.values()),
                 follows=sum(v=='takip_ediyor' for v in choices.values()),
                 partial=sum(v=='kismen' for v in choices.values()),
                 does_not_follow=sum(v=='takip_etmiyor' for v in choices.values()),
                 confirmed_source_ids=[i for i,v in choices.items() if v=='takip_ediyor'],
                 previous_two_examples_confirmed=True,individual_note_accuracy_measured=False,
                 main_melody_separated=False,training_started=False)
    (OUT/'inceleme_sonucu.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyse',action='store_true')
    args=parser.parse_args()
    analyse() if args.analyse else main()
