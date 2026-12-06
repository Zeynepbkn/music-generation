"""Two fixed, previously heard excerpts: original vs pYIN vs pretrained Basic Pitch labels."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.data.note_extraction import synthesize,note_name
from src.eval.vocoder_comparison import loudness_match
import numpy as np
import soundfile as sf

SOURCE=Path('experiments/secilen_kayitlar_nota_kontrolu')
OUT=Path('experiments/basic_pitch_iki_kesit')
IDS=('nota14_a99362','nota31_449f0c')


def main():
    from src.data.basic_pitch_backend import load_labeler,transcribe,coverage,provenance
    page=OUT/'sayfa'
    for folder in (page/'audio',page/'notes'):
        folder.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))
    selected=[next(r for r in manifest['clips'] if r['id']==clip_id) for clip_id in IDS]
    spec=dict(**provenance(),fixed_source_ids=list(IDS),selection_before_inference=True)
    if (OUT/'provenance.json').exists() and json.loads((OUT/'provenance.json').read_text())!=spec:
        raise ValueError('existing comparison uses another model or settings; preserve its reviews')
    (OUT/'provenance.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    labeler=load_labeler()
    results=[]
    for i,source in enumerate(selected,1):
        clip=f'ornek{i:02d}'
        original=Path(source['source']['audio_file'])
        digest=hashlib.sha256(original.read_bytes()).hexdigest()
        if digest!=source['source_audio_sha256']:
            raise ValueError('the original reviewed excerpt changed')
        wave,rate=sf.read(original,dtype='float32')
        duration=len(wave)/rate
        print(f'TRANSCRIBE {i}/2 {source["id"]}',flush=True)
        events,arrays,midi=transcribe(original,labeler,duration)
        for event in events:
            event['note']=note_name(event['midi'])
        np.savez_compressed(page/'notes'/f'{clip}_activations.npz',**arrays)
        midi.write(str(page/'notes'/f'{clip}.mid'))
        with (page/'notes'/f'{clip}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['start','end','midi','activation_mean','human_verified','note'])
            writer.writeheader()
            writer.writerows(events)
        notes=synthesize(events,len(wave),rate)
        if events:
            notes=loudness_match(notes,rate)
        shutil.copyfile(original,page/'audio'/f'{clip}_original.wav')
        shutil.copyfile(SOURCE/'sayfa/audio'/f'{source["id"]}_notes.wav',page/'audio'/f'{clip}_pyin.wav')
        sf.write(page/'audio'/f'{clip}_basicpitch.wav',notes,rate,subtype='PCM_16')
        sf.write(page/'audio'/f'{clip}_overlay.wav',.5*wave+.5*notes,rate,subtype='PCM_16')
        record=dict(id=clip,source_id=source['id'],track_id=source['track_id'],style=source['style'],
                    source_sha256=digest,duration=duration,pyin_notes=source['notes'],
                    pyin_coverage=source['coverage'],basic_pitch_notes=len(events),
                    basic_pitch_coverage=coverage(events,duration),events=events,
                    main_melody_separated=False,human_verified=False)
        (page/'notes'/f'{clip}.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        results.append(record)
        print(json.dumps({k:v for k,v in record.items() if k!='events'}),flush=True)
    data=[{k:v for k,v in r.items() if k!='events'} for r in results]
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    template=r'''<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>İki kesitte nota çıkarımı karşılaştırması</title><style>body{max-width:860px;margin:auto;padding:20px;font:17px/1.6 system-ui;background:#f6f6f2;color:#20252b}
header{position:sticky;top:0;background:#f6f6f2;padding:10px 0}h1{font-size:23px;margin:0}h2{font-size:20px}section{background:white;border:1px solid #ddd;border-radius:12px;padding:18px;margin:24px 0}
audio{width:100%}label{display:block;margin:8px 0}.meta{color:#56616c;font-size:14px}</style></head><body>
<header><h1>Yeni nota çıkarıcı: aynı iki kayıt</h1><span id="status"></span></header>
<p>Basic Pitch yalnızca hazır nota çıkarıcısı olarak kullanıldı. Müzik üreticisi eğitilmedi veya değiştirilmedi.
Önce orijinali, sonra eski ve yeni notaları dinle. Basit tını her iki çıkarıcıda aynıdır.</p>
<p><b>Yeni çıkarım aynı anda birden fazla nota içerebilir; ana melodi ayrıca ayrılmış değildir.</b>
Daha çok ses veya daha az boşluk, doğru nota çıkarımı anlamına gelmez. Nota hareketi, oktav, zamanlama ve eşliğe dikkat et.</p>
<main id="list"></main><script>
const ITEMS=__ITEMS__,KEY='basic-pitch-comparison-__KEY__';let saved={};try{saved=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
function csv(){return 'id,choice\n'+ITEMS.map(i=>i.id+','+(saved[i.id]||'')).join('\n')+'\n'}
let timer;function save(){localStorage.setItem(KEY,JSON.stringify(saved));clearTimeout(timer);timer=setTimeout(()=>{
fetch('kaydet',{method:'POST',headers:{'Content-Type':'text/csv'},body:csv()}).then(r=>document.getElementById('status').textContent=ITEMS.filter(i=>saved[i.id]).length+'/2 değerlendirildi · '+(r.ok?'kaydedildi':'kayıt başarısız'))
.catch(()=>document.getElementById('status').textContent='Sunucuya kayıt yapılamadı');},300)}
const list=document.getElementById('list');
for(const it of ITEMS){const box=document.createElement('section'),h=document.createElement('h2');h.textContent=it.id+' · '+it.style;box.append(h);
for(const [suffix,title] of [['original','1. Orijinal müzik'],['pyin','2. Eski pYIN notaları'],['basicpitch','3. Yeni Basic Pitch notaları (çok sesli)'],['overlay','4. Orijinal + yeni notalar birlikte']]){
const p=document.createElement('p'),a=document.createElement('audio');p.textContent=title;a.controls=true;a.preload='none';a.src='audio/'+it.id+'_'+suffix+'.wav';box.append(p,a)}
const q=document.createElement('p');q.textContent='Yeni nota çıktısı orijinaldeki notaları ne kadar takip ediyor?';box.append(q);
for(const [value,label] of [['takip_ediyor','Büyük ölçüde takip ediyor'],['kismen','Kısmen; eksikler veya yanlış notalar var'],['takip_etmiyor','Takip etmiyor / kullanılabilir değil']]){
const l=document.createElement('label'),r=document.createElement('input');r.type='radio';r.name=it.id;r.checked=saved[it.id]===value;r.onchange=()=>{saved[it.id]=value;save()};l.append(r,' '+label);box.append(l)}
const link=document.createElement('a');link.href='notes/'+it.id+'.mid';link.download='';link.textContent='Tahmini MIDI indir';box.append(link);list.append(box)}
document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',()=>document.querySelectorAll('audio').forEach(b=>{if(a!==b)b.pause()})));save();
</script></body></html>'''
    document=template.replace('__ITEMS__',json.dumps(data,ensure_ascii=False)).replace('__KEY__',key)
    (page/'index.html.tmp').write_text(document,encoding='utf-8')
    os.replace(page/'index.html.tmp',page/'index.html')
    (OUT/'results.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    (OUT/'hazir.json').write_text(json.dumps(dict(excerpts=2,audio_files=8,training_started=False)))
    print('READY: two-excerpt comparison; transcription correctness still unverified',flush=True)


def analyse():
    items=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    expected={i['id'] for i in items}
    with (OUT/'inceleme.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    choices={}
    for row in rows:
        if row['id'] not in expected or row['id'] in choices:
            raise ValueError('unknown or duplicate comparison ID')
        if row['choice'] not in ('','takip_ediyor','kismen','takip_etmiyor'):
            raise ValueError('unknown comparison choice')
        choices[row['id']]=row['choice']
    result=dict(total=2,answered=sum(bool(v) for v in choices.values()),choices=choices,
                follows=sum(v=='takip_ediyor' for v in choices.values()),
                partial=sum(v=='kismen' for v in choices.values()),
                does_not_follow=sum(v=='takip_etmiyor' for v in choices.values()),
                main_melody_separated=False,note_accuracy_measured=False,
                training_started=False,expanded_to_36=False)
    (OUT/'inceleme_sonucu.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyse',action='store_true')
    args=parser.parse_args()
    analyse() if args.analyse else main()
