"""Human source selection across genres; keeps original sealed splits and labels untouched."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.chroma_guides import check_mel_alignment
from src.data.mel_dataset import load_split
from src.data.preprocess import load_clean
from src.data.make_listening_set import PAGE
from src.data.token_dataset import FRAME_RATE
from src.eval.vocoder_comparison import loudness_match

import numpy as np
import soundfile as sf
import yaml

STYLES = dict(ambient='Ambient', chillout='Chillout', classical='Klasik', easylistening='Hafif müzik',
              electronic='Elektronik', jazz='Caz', lofi='Lo-fi', newage='New age', other='Diğer', soundtrack='Film müziği')
LEADS = {'flute','oboe','violin','cello','clarinet','saxophone','trumpet','piano','electricpiano',
         'classicalguitar','acousticguitar','guitar','electricguitar','harp','harmonica'}


def instrument_set(row):
    return {t.split(':',1)[1] for t in row['tags'].split('|') if t.startswith('instrument:')}


def rank(row):
    ins = instrument_set(row)
    # Metadata is just a queueing heuristic. No score here certifies monophony or melody quality.
    score = 3*bool(ins & LEADS)-.8*max(0,len(ins)-1)
    score -= 2*bool(ins & {'orchestra','strings','drums','drummachine','pad'})
    score -= 2*bool({'genre:orchestral','genre:symphonic','genre:drone'} & set(row['tags'].split('|')))
    return -score, hashlib.sha256(('melody-source-19:'+row['track_id']).encode()).hexdigest()


def select(rows, per_style, excluded_tracks=None, min_duration=20):
    previous = Path('experiments/klasik_nota_rehberi_kontrolu/setup.json')
    exclude = {r['track_id'] for r in json.loads(previous.read_text(encoding='utf-8'))['clips']} if previous.exists() else set()
    exclude.update(excluded_tracks or ())
    selected, seen_artists = [], set()
    for style in STYLES:
        pool = sorted([r for r in rows if r['style']==style and float(r['duration'])>=min_duration
                       and r['track_id'] not in exclude], key=rank)
        used_instruments, used_tracks = set(), set()
        for _ in range(per_style):
            available = [r for r in pool if r['track_id'] not in used_tracks and r['artist'] not in seen_artists]
            if not available:
                raise ValueError(f'not enough independent artist candidates for {style}')
            # Among comparably ranked candidates prefer a different instrument-tag combination.
            best = rank(available[0])[0]
            diverse = [r for r in available if rank(r)[0] <= best+1. and
                       tuple(sorted(instrument_set(r))) not in used_instruments]
            row = (diverse or available)[0]
            selected.append(row)
            seen_artists.add(row['artist'])
            used_tracks.add(row['track_id'])
            used_instruments.add(tuple(sorted(instrument_set(row))))
    return selected


def analyse(out):
    items = json.loads((out/'manifest.json').read_text(encoding='utf-8'))['clips']
    expected = {i['id']:i for i in items}
    with (out/'secimler.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    answers = {}
    for row in rows:
        if row['id'] not in expected or row['id'] in answers:
            raise ValueError('unknown or duplicated source ID')
        item = expected[row['id']]
        if row['track_id'] != item['track_id'] or row['group'] != STYLES[item['style']]:
            raise ValueError('ratings belong to another source selection')
        if row['rating'] not in ('','ok','maybe','no'):
            raise ValueError('unknown choice')
        answers[row['id']] = row
    approved, uncertain = [], []
    for item in items:
        answer = answers.get(item['id'],{})
        if answer.get('rating') in ('ok','maybe'):
            target = approved if answer['rating']=='ok' else uncertain
            target.append({**item, 'review_note':answer.get('note',''),
                           'source_human_selected':answer['rating']=='ok', 'notes_human_verified':False})
    fields = ['id','track_id','style','artist','source_path','source_split','clean_start_seconds','start_token',
              'duration','audio_file','excerpt_sha256','review_note','source_human_selected','notes_human_verified']
    for filename, records in (('approved_clips.csv',approved),('uncertain_clips.csv',uncertain)):
        with (out/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(records)
    summary=dict(total=len(items),answered=sum(bool(a['rating']) for a in answers.values()),
                 approved=len(approved),uncertain=len(uncertain),
                 rejected=sum(a['rating']=='no' for a in answers.values()),
                 training_started=False,note_labels_verified=False)
    (out/'selection_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


def make(out,per_style,round_number=1,clip_seconds=15):
    if (out/'manifest.json').exists():
        raise FileExistsError('this selection already exists; use a new round to preserve clips and reviews')
    page=out/'sayfa'
    (page/'audio').mkdir(parents=True,exist_ok=True)
    audio=yaml.safe_load(Path('configs/data.yaml').read_text(encoding='utf-8'))['audio']
    prior_manifests = list(out.parent.rglob('manifest.json')) if round_number > 1 else []
    excluded = {c['track_id'] for path in prior_manifests
                for c in json.loads(path.read_text(encoding='utf-8'))['clips']}
    min_duration = 20 if clip_seconds == 15 else clip_seconds + 10
    picked=select(load_split('data/manifests/tracks.csv','train'),per_style,excluded,min_duration)
    samples=round(clip_seconds*FRAME_RATE)*1024
    clips,items=[],[]
    for n,row in enumerate(picked,1):
        wave,_=load_clean(row['path'],audio)
        if wave is None or len(wave)<samples:
            raise ValueError('candidate too short after cleaning')
        mel=np.load(Path(audio['mel_dir'])/(row['track_id']+'.npy'),mmap_mode='r')
        error=check_mel_alignment(wave,mel,audio)
        first=max(0,(len(wave)-samples)//(2*1024))*1024
        excerpt=wave[first:first+samples]
        digest=hashlib.sha256(excerpt.tobytes()).hexdigest()
        clip_id=f'aday{n:02d}_{digest[:6]}'
        file='audio/'+clip_id+'.wav'
        sf.write(page/file,loudness_match(excerpt,audio['sample_rate']),audio['sample_rate'],subtype='PCM_16')
        record=dict(id=clip_id,track_id=row['track_id'],style=row['style'],artist=row['artist'],
                    tags=row['tags'],source_path=row['path'],source_split='train',clean_start_seconds=first/audio['sample_rate'],
                    start_token=first//1024,duration=len(excerpt)/audio['sample_rate'],audio_file=str(page/file),
                    excerpt_sha256=digest,mel_alignment_db=error,metadata_is_unverified=True)
        clips.append(record)
        items.append(dict(id=clip_id,group=STYLES[row['style']],track_id=row['track_id'],file=file,
                          artist=row['artist'],tags=row['tags'],seconds=record['duration']))
        print(f'SOURCE {n}/{len(picked)} {row["style"]} {row["track_id"]} ready',flush=True)
    manifest=dict(task='human selection of clear melody sources',round=round_number,per_style=per_style,seconds=clip_seconds,clips=clips,
                  excluded_prior_tracks=sorted(excluded),
                  original_manifest_sha256=hashlib.sha256(Path('data/manifests/tracks.csv').read_bytes()).hexdigest(),
                  training_started=False)
    key=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    introduction=('Her kayıtta tek bir melodik çizgiyi rahatça takip edebiliyor musun? '
        'Tercihimiz eşliği az, notaları ayrı duyulan bir enstrüman. Türü sevip sevmediğine göre değil, '
        'nota çıkarmaya uygunluğuna göre seç. Yoğun akor, davul, bas veya birden fazla baskın ses '
        'melodiyi örtüyorsa Uygun değil; emin değilsen Emin değilim seç. '
        'Yalnızca bir bölüm uygunsa, Uygun seçip temiz aralığı not yaz (ör. 6–18 sn). '
        'Enstrüman etiketlerini önceden göstermiyoruz; seçim senin dinlemene dayanacak. '
        'Seçilen sesler daha sonra nota çıkarımıyla ayrıca doğrulanacak.')
    document=PAGE.replace('__TITLE__',f'Melodik kaynak seçimi · Liste {round_number}').replace('__INTRO__',introduction)
    document=document.replace('__ITEMS__',json.dumps(items,ensure_ascii=False)).replace('__KEY__','melody-source-'+key)
    old='[["ok","Uygun"],["no","Uygun değil"],["vocal","Vokal var"]]'
    if old not in document:
        raise ValueError('source review template changed')
    document=document.replace(old,'[["ok","Uygun — melodi belirgin"],["maybe","Emin değilim"],["no","Uygun değil"]]')
    old='meta.textContent = it.artist + " · " + it.tags;'
    if old not in document:
        raise ValueError('source metadata template changed')
    document=document.replace(old,'meta.textContent = it.id + " · " + it.seconds.toFixed(1) + " saniye";')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (page/'index.html.tmp').write_text(document,encoding='utf-8')
    os.replace(page/'index.html.tmp',page/'index.html')
    (out/'hazir.json').write_text(json.dumps(dict(clips=len(items),styles=len(STYLES),ready=True)))
    print(f'READY: {len(items)} clips across {len(STYLES)} genres',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-style',type=int,choices=(1,2,3,4),default=2)
    parser.add_argument('--round',type=int,default=1)
    parser.add_argument('--seconds',type=int,choices=(15,30),default=15)
    parser.add_argument('--analyse',action='store_true')
    args=parser.parse_args()
    if args.round < 1:
        parser.error('--round must be positive')
    folder = f'tur_basina_{args.per_style}' if args.round==1 else f'liste_{args.round}_tur_basina_{args.per_style}'
    out=Path('experiments/melodi_kaynak_secimi')/folder
    analyse(out) if args.analyse else make(out,args.per_style,args.round,args.seconds)
