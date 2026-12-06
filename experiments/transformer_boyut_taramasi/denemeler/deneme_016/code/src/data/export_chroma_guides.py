"""Export original train/validation chroma; refuses mismatched waveform/mel/token timelines."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.chroma_guides import N_FFT, STRIDE, chroma_guide, check_mel_alignment
from src.data.mel_dataset import load_split
from src.data.preprocess import load_clean


def export_one(job):
    row, audio, token_dir, out_dir = job
    result = dict(track_id=row['track_id'], split=row['split'], style=row['style'])
    try:
        path = Path(out_dir) / f"{row['track_id']}.npy"
        token_path = Path(token_dir) / f"{row['track_id']}.npy"
        tokens = np.load(token_path, mmap_mode='r')
        stamp = Path(str(path) + '.json')
        source = Path(row['path']).stat()
        fingerprint = dict(size=source.st_size, mtime_ns=source.st_mtime_ns,
                           token_frames=tokens.shape[1])
        if path.exists() and stamp.exists() and json.loads(stamp.read_text())['source'] == fingerprint:
            guide = np.load(path, mmap_mode='r')
            if guide.shape == (tokens.shape[1], 13):
                return dict(**result, status='cached', frames=len(guide), alignment_db='')
        wave, _ = load_clean(row['path'], audio)
        if wave is None:
            raise ValueError('audio is too short after cleaning')
        mel = np.load(Path(audio['mel_dir']) / f"{row['track_id']}.npy", mmap_mode='r')
        error = check_mel_alignment(wave, mel, audio)
        guide = chroma_guide(wave, audio)
        if guide.shape != (tokens.shape[1], 13) or not np.isfinite(guide).all():
            raise ValueError(f'guide shape {guide.shape}, tokens {tokens.shape}')
        tmp = Path(str(path) + '.tmp.npy')
        np.save(tmp, guide.astype(np.float16))
        os.replace(tmp, path)
        stamp.write_text(json.dumps(dict(source=fingerprint, alignment_db=error)), encoding='utf-8')
        return dict(**result, status='ok', frames=len(guide), alignment_db=error)
    except Exception as exc:
        return dict(**result, status='failed', error=str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', default='data/manifests/tracks.csv')
    p.add_argument('--token-dir', default='data/cache/tokens/vqvae_rvq4_x4_main')
    p.add_argument('--out-dir', default='data/cache/chroma_wave_v1')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--per-style', type=int, default=0, help='0 exports all train/validation tracks')
    args = p.parse_args()
    audio = yaml.safe_load(Path('configs/data.yaml').read_text(encoding='utf-8'))['audio']
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    schema = dict(version=1, n_fft=N_FFT, token_stride=STRIDE, features=13, tuning=0,
                  band_hz=[65.4, 2093.], activity_relative_power=1e-6, audio_config=audio)
    schema_path = out / 'schema.json'
    if schema_path.exists() and json.loads(schema_path.read_text()) != schema:
        raise ValueError('incompatible cache schema; choose a new output directory')
    schema_path.write_text(json.dumps(schema, indent=2), encoding='utf-8')
    rows = []
    for split in ('train', 'validation'):
        group = sorted(load_split(args.manifest, split), key=lambda r: (r['style'], r['track_id']))
        counts = {}
        for row in group:
            counts[row['style']] = counts.get(row['style'], 0) + 1
            if not args.per_style or counts[row['style']] <= args.per_style:
                rows.append(row)
    manifest_hash = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    print(f'Exporting {len(rows)} train/validation tracks; test excluded; workers={args.workers}', flush=True)
    started, failures = time.time(), 0
    jobs = [(r, audio, args.token_dir, str(out)) for r in rows]
    report_path = out / ('report_preview.csv' if args.per_style else 'report.csv')
    fields = ['track_id', 'split', 'style', 'status', 'frames', 'alignment_db', 'error']
    with report_path.open('w', newline='', encoding='utf-8') as f, ProcessPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, result in enumerate(pool.map(export_one, jobs), 1):
            writer.writerow(result)
            f.flush()
            if result['status'] == 'failed':
                failures += 1
                print(json.dumps(result), flush=True)
            if i % 25 == 0 or i == len(rows):
                print(f'GUIDES {i}/{len(rows)} failed={failures} elapsed={(time.time()-started)/60:.1f}min', flush=True)
    summary = dict(tracks=len(rows), failed=failures, seconds=time.time()-started, manifest_sha256=manifest_hash,
                   preview=bool(args.per_style), report=str(report_path))
    (out / ('summary_preview.json' if args.per_style else 'summary.json')).write_text(json.dumps(summary, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
