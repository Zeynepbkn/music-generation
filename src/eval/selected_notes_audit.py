"""Extract review-only notes from user-approved excerpts across genres; no model training."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.data.note_extraction import extract,synthesize,MIN_VOICING,MIN_NOTE_SECONDS
from src.data.curate_melody_sources import STYLES,analyse as analyse_sources
from src.eval.classical_note_audit import plot_pitch
from src.eval.vocoder_comparison import loudness_match
import numpy as np
import soundfile as sf

ROOT=Path('experiments/melodi_kaynak_secimi')
OUT=Path('experiments/secilen_kayitlar_nota_kontrolu')


def merge_sources():
    collections=[]
    for manifest in ROOT.glob('*/manifest.json'):
        folder=manifest.parent
        if (folder/'secimler.csv').exists():
            info=json.loads(manifest.read_text(encoding='utf-8'))
            collections.append((info.get('round',1),folder))
    approved,seen,hashes=[],set(),{}
    for _,folder in sorted(collections):
        analyse_sources(folder)
        file=folder/'approved_clips.csv'
        hashes[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
        with file.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                key=(row['track_id'],int(row['start_token']))
                if key in seen:
                    raise ValueError('duplicated approved excerpt')
                if row['source_split']!='train':
                    raise ValueError('only original training excerpts may enter this review pool')
                seen.add(key)
                approved.append({**row,'source_collection':str(folder),
                                 'source_human_selected':True,'notes_human_verified':False})
    if not approved:
        raise ValueError('no user-approved excerpts')
    with (ROOT/'approved_pool.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(approved[0]))
        writer.writeheader()
        writer.writerows(approved)
    return approved,hashes


def unknown_intervals(events,duration):
    gaps,cursor=[],0.
    for event in events:
        if event['start']>cursor:
            gaps.append(dict(start=cursor,end=event['start'],label='unknown'))
        cursor=event['end']
    if cursor<duration:
        gaps.append(dict(start=cursor,end=duration,label='unknown'))
    return gaps


def main():
    sources,hashes=merge_sources()
    page=OUT/'sayfa'
    for folder in (page/'audio',page/'notes',page/'plots'):
        folder.mkdir(parents=True,exist_ok=True)
    spec=dict(source_reviews=hashes,extractor_sha256=hashlib.sha256(Path('src/data/note_extraction.py').read_bytes()).hexdigest(),
              voicing_threshold=MIN_VOICING,min_note_seconds=MIN_NOTE_SECONDS,training_started=False)
    spec_path=OUT/'spec.json'
    if spec_path.exists() and json.loads(spec_path.read_text())!=spec:
        raise ValueError('source decisions or extractor changed; preserve this review and start another batch')
    spec_path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    items=[]
    for n,source in enumerate(sources,1):
        source_path=Path(source['audio_file'])
        source_hash=hashlib.sha256(source_path.read_bytes()).hexdigest()
        clip=f'nota{n:02d}_{source_hash[:6]}'
        record_file=page/'notes'/(clip+'.json')
        if record_file.exists():
            record=json.loads(record_file.read_text(encoding='utf-8'))
            if record['source_audio_sha256']!=source_hash:
                raise ValueError('source audio changed')
            items.append(record)
            print(f'NOTES {n}/{len(sources)} {source["style"]} cached',flush=True)
            continue
        wave,rate=sf.read(source_path,dtype='float32')
        if rate!=22050 or wave.ndim!=1 or abs(len(wave)/rate-float(source['duration']))>.001:
            raise ValueError('source audio format or excerpt timing changed')
        print(f'EXTRACT {n}/{len(sources)} {source["style"]} {source["track_id"]}',flush=True)
        events,pitch=extract(wave,rate)
        notes=synthesize(events,len(wave),rate)
        if events:
            notes=loudness_match(notes,rate)
        for suffix,value in (('original',wave),('notes',notes),('overlay',.5*wave+.5*notes)):
            sf.write(page/'audio'/f'{clip}_{suffix}.wav',value,rate,subtype='PCM_16')
        np.savez_compressed(page/'notes'/f'{clip}_pitch.npz',**pitch)
        plot_pitch(pitch,events,page/'plots'/f'{clip}.svg')
        offset=float(source['clean_start_seconds'])
        note_rows=[dict(**e,clean_source_start=offset+e['start'],clean_source_end=offset+e['end'],human_verified=False)
                   for e in events]
        record=dict(id=clip,source=source,style=source['style'],track_id=source['track_id'],duration=len(wave)/rate,
                    source_audio_sha256=source_hash,notes=len(events),
                    coverage=sum(e['end']-e['start'] for e in events)/(len(wave)/rate),
                    events=note_rows,unlabelled_intervals=unknown_intervals(events,len(wave)/rate),
                    source_human_selected=True,notes_human_verified=False)
        record_file.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        with (page/'notes'/f'{clip}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['start','end','midi','note','voicing_probability',
                                                'clean_source_start','clean_source_end','human_verified'])
            writer.writeheader()
            writer.writerows(note_rows)
        items.append(record)
        print(f'READY {clip}: {len(events)} notes; coverage={record["coverage"]:.2f}; correctness unverified',flush=True)
    # A small first screen; selection is only for review convenience, never automatic acceptance.
    queue=[]
    for style in STYLES:
        choices=sorted([r for r in items if r['style']==style and r['notes']>0],key=lambda r:-r['coverage'])
        if choices:
            queue.append(choices[0]['id'])
    coverage_by_id={r['id']:r['coverage'] for r in items}
    queue=sorted(queue,key=lambda i:-coverage_by_id[i])[:4]
    manifest=dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),clips=items,initial_review_ids=queue,
                  training_started=False,note_accuracy_measured=False)
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    make_page(page,items,queue,spec)
    summary=dict(sources=len(items),with_notes=sum(r['notes']>0 for r in items),
                 empty=sum(r['notes']==0 for r in items),initial_review_count=len(queue),training_started=False,
                 median_coverage=float(np.median([r['coverage'] for r in items])),
                 max_coverage=max(r['coverage'] for r in items),coverage_is_not_accuracy=True)
    (OUT/'hazir.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('READY '+json.dumps(summary),flush=True)


def make_page(page,items,queue,spec):
    payload=[dict(id=r['id'],style=STYLES[r['style']],track_id=r['track_id'],notes=r['notes'],coverage=r['coverage'],
                  duration=r['duration'],initial=r['id'] in queue) for r in items]
    storage=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    template=r'''<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Seçtiğin kayıtlardan çıkarılan notalar</title><style>body{max-width:900px;margin:auto;padding:20px;font:17px/1.6 system-ui;background:#f6f6f2;color:#20252b}
header{position:sticky;top:0;background:#f6f6f2;padding:10px 0;border-bottom:1px solid #bbb}h1{font-size:23px;margin:0}h2{font-size:20px}
section{background:white;border:1px solid #ddd;border-radius:12px;margin:22px 0;padding:18px}audio,img{width:100%}label{display:inline-block;margin:8px 18px 8px 0}
button{font:inherit;padding:8px 14px}.meta{color:#56616c;font-size:14px}[hidden]{display:none!important}</style></head><body>
<header><h1>Seçtiğin müziklerin nota çizgileri</h1><div id="status"></div></header>
<p>Kaynak müzikleri zaten seçtin. Bu kez <b>çıkarılan notaların orijinaldeki ana melodiyi takip edip etmediğini</b> kontrol ediyoruz.
Basit tını ses rengini taklit etmez; nota yönüne, oktava ve zamanlamaya bak. Boş bırakılan aralıklar doğrulanmış sus değildir.</p>
<p>Önce farklı türlerden __COUNT__ örnek gösteriliyor; istersen bütün kaynakları açabilirsin.
Otomatik kapsam oranı doğruluk puanı değildir. Etiketsiz aralıklar eğitimde yanlışlıkla sus sayılmayacak.</p>
<button id="all">Tüm __TOTAL__ kaydı göster</button><main id="list"></main><script>
const ITEMS=__ITEMS__,KEY='selected-note-review-__KEY__';
let saved={};try{saved=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
function csv(){return 'id,choice\n'+ITEMS.map(i=>i.id+','+(saved[i.id]||'')).join('\n')+'\n'}
let timer;function save(){localStorage.setItem(KEY,JSON.stringify(saved));clearTimeout(timer);timer=setTimeout(()=>{
fetch('kaydet',{method:'POST',headers:{'Content-Type':'text/csv'},body:csv()}).then(r=>{
document.getElementById('status').textContent=ITEMS.filter(i=>saved[i.id]).length+'/'+ITEMS.length+' değerlendirildi · '+(r.ok?'kaydedildi':'kayıt başarısız')})
.catch(()=>document.getElementById('status').textContent='Sunucuya kayıt yapılamadı');},300)}
const list=document.getElementById('list');
for(const it of ITEMS){const box=document.createElement('section');box.hidden=!it.initial;box.dataset.extra=it.initial?'no':'yes';
const title=document.createElement('h2');title.textContent=it.id+' · '+it.style;box.append(title);
const meta=document.createElement('p');meta.className='meta';meta.textContent=it.track_id+' · '+it.notes+' tahmini nota · kapsam %'+Math.round(it.coverage*100);box.append(meta);
for(const [suffix,label] of [['original','Orijinal kayıt'],['notes','Çıkarılan notalar — basit tını'],['overlay','Orijinal ve nota çizgisi birlikte']]){
if(!it.notes&&suffix!=='original')continue;
const text=document.createElement('p');text.textContent=label;const audio=document.createElement('audio');audio.controls=true;audio.preload='none';audio.src='audio/'+it.id+'_'+suffix+'.wav';box.append(text,audio)}
if(!it.notes){const warning=document.createElement('p');warning.textContent='Bu kesitte seçilen eşikle nota çıkarılamadı; yeni eğitim etiketi olarak hazır değil.';box.append(warning)}
const detail=document.createElement('details'),summary=document.createElement('summary');summary.textContent='Grafik ve nota dosyaları';
const image=document.createElement('img');image.src='plots/'+it.id+'.svg';image.loading='lazy';image.alt='Tahmini perde ve nota olayları';
const link=document.createElement('a');link.href='notes/'+it.id+'.csv';link.textContent='Nota CSV indir';link.download='';detail.append(summary,image,link);box.append(detail);
const opts=document.createElement('div');for(const [value,label] of [['uygun','Ana melodiyi takip ediyor'],['duzeltme','Eksik / düzeltilmeli / emin değilim'],['uygun_degil','Takip etmiyor']]){
const l=document.createElement('label'),r=document.createElement('input');r.type='radio';r.name=it.id;r.disabled=!it.notes&&value==='uygun';r.checked=saved[it.id]===value;r.onchange=()=>{saved[it.id]=value;save()};l.append(r,' '+label);opts.append(l)}
box.append(opts);list.append(box)}
document.getElementById('all').onclick=()=>{document.querySelectorAll('section').forEach(s=>s.hidden=false);document.getElementById('all').hidden=true};
document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',()=>document.querySelectorAll('audio').forEach(b=>{if(a!==b)b.pause()})));
save();</script></body></html>'''
    document=template.replace('__ITEMS__',json.dumps(payload,ensure_ascii=False))
    document=document.replace('__KEY__',storage).replace('__TOTAL__',str(len(items))).replace('__COUNT__',str(len(queue)))
    (page/'index.html.tmp').write_text(document,encoding='utf-8')
    os.replace(page/'index.html.tmp',page/'index.html')


def analyse_notes():
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    expected={r['id']:r for r in manifest['clips']}
    with (OUT/'inceleme.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    choices={}
    for row in rows:
        if row['id'] not in expected or row['id'] in choices:
            raise ValueError('unknown or duplicated note review ID')
        if row['choice'] not in ('','uygun','duzeltme','uygun_degil'):
            raise ValueError('unknown note review choice')
        if row['choice']=='uygun' and not expected[row['id']]['notes']:
            raise ValueError('empty extraction cannot be accepted as a note sequence')
        choices[row['id']]=row['choice']
    confirmed=[dict(**r,human_line_match_confirmed=True) for i,r in expected.items() if choices.get(i)=='uygun']
    summary=dict(total=len(expected),answered=sum(bool(v) for v in choices.values()),
                 line_match_confirmed=len(confirmed),needs_correction=sum(v=='duzeltme' for v in choices.values()),
                 rejected=sum(v=='uygun_degil' for v in choices.values()),
                 initial_review_completed=all(choices.get(i) for i in manifest['initial_review_ids']),
                 individual_note_accuracy_measured=False,training_started=False)
    (OUT/'reviewed_note_candidates.json').write_text(json.dumps(confirmed,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'inceleme_sonucu.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyse',action='store_true')
    args=parser.parse_args()
    analyse_notes() if args.analyse else main()
