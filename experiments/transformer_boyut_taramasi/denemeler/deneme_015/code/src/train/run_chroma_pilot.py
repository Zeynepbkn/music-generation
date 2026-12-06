"""Wait for the verified guide export, then train and render the bounded pilot automatically."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
EXP = Path('experiments/chroma_rehber_pilot')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait-for-guides', action='store_true')
    args = p.parse_args()
    EXP.mkdir(parents=True, exist_ok=True)
    page = EXP/'dinleme/sayfa'
    page.mkdir(parents=True, exist_ok=True)
    status_path = EXP/'durum.json'
    def status(stage, error=None):
        value = dict(stage=stage, updated=time.strftime('%Y-%m-%d %H:%M:%S'), error=error)
        status_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        with (EXP/'pipeline.log').open('a', encoding='utf-8') as f:
            f.write(json.dumps(value, ensure_ascii=True)+'\n')
        print(json.dumps(value, ensure_ascii=True), flush=True)
    def run(script):
        with (EXP/'pipeline.log').open('a', encoding='utf-8') as f:
            subprocess.run([sys.executable, '-X', 'utf8', script], check=True, cwd=ROOT,
                           stdout=f, stderr=subprocess.STDOUT)
    ready = EXP/'dinleme/hazir.json'
    if not ready.exists():
        (page/'index.html').write_text('<!doctype html><html lang="tr"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="20">'
            '<title>Kroma rehberli pilot</title><body style="font:18px system-ui;max-width:760px;margin:60px auto;padding:20px">'
            '<h1>Dinleme örnekleri hazırlanıyor</h1><p>Rehber verilerinin hazırlanmasının ardından kısa pilot eğitim '
            've ses üretimi otomatik çalışacak. Hazır olduğunda bu sayfada 20 karşılaştırma grubu açılacak.</p>'
            '<p>Sayfa 20 saniyede bir yenilenir.</p></body></html>', encoding='utf-8')
    server_log = (EXP/'dinleme/sunucu.log').open('a', encoding='utf-8')
    server = subprocess.Popen([sys.executable, '-X', 'utf8', 'src/eval/listening_server.py', '--page', str(page),
        '--out', str(EXP/'dinleme/puanlar.csv'), '--port', '8625'], cwd=ROOT,
        stdout=server_log, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    time.sleep(1)
    if server.poll() is not None:
        raise RuntimeError('listening server did not start; see dinleme/sunucu.log')
    try:
        summary_path = Path('data/cache/chroma_wave_v1/summary.json')
        if args.wait_for_guides:
            status('rehber_verisi_hazirlaniyor')
            while not summary_path.exists():
                report = summary_path.parent/'report.csv'
                if report.exists() and time.time()-report.stat().st_mtime > 1800:
                    raise RuntimeError('guide export made no progress for 30 minutes')
                time.sleep(15)
        else:
            status('rehber_verisi_hazirlaniyor')
            run('src/data/export_chroma_guides.py')
        if json.loads(summary_path.read_text())['failed']:
            raise RuntimeError('guide alignment/export failures; training was not started')
        status('pilot_egitimi')
        if not (EXP/'training_finished.json').exists():
            run('src/train/train_chroma_pilot.py')
        status('dinleme_sesleri_uretiliyor')
        if not ready.exists():
            run('src/eval/chroma_pilot_listening.py')
        status('dinleme_hazir')
    except Exception as exc:
        status('hata', str(exc))
        (page/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Pilot durdu</h1>'
            '<p>Bir kontrol veya işlem başarısız oldu. Günlükler kontrol edilmeden sonraki aşamaya geçilmeyecek.</p>', encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
