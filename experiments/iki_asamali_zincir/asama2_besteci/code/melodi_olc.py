"""asama2_besteci §6 (reported only): the melody measures of asama1_seslestirici/kod/melodi_olc.py (nota_orani,
baslangic_hizi, perde_entropisi, ton_netligi; Basic Pitch ICASSP 2022 ONNX) for the 99 zincir clips. The other sources
(referans, gercek, seslestirici, hibrit_v2, sifirdan) are the same clips as stage 1 and are copied from
asama1_seslestirici/olcumler/melodi.json, not recomputed. Writes olcumler/{melodi.json, melodi_kesitler.csv}. Project
environment:
    python -X utf8 experiments/iki_asamali_zincir/asama2_besteci/kod/melodi_olc.py"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak2 import A1, A1_MEASURES, MEASURE_CLIPS2, MEASURES2, ROOT, Log  # noqa: E402


def _stage1():
    """asama1_seslestirici/kod/melodi_olc.py (same file name as this one, so loaded by path)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("a1_melodi_olc", os.path.join(A1, "kod", "melodi_olc.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_a1 = _stage1()
TRUE_FPS, measures = _a1.TRUE_FPS, _a1.measures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=MEASURE_CLIPS2, help="code test only: another clip root")
    p.add_argument("--cikti", default=MEASURES2, help="code test only: another output folder")
    p.add_argument("--limit", type=int, help="code test only: first N clips")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    sys.path.insert(0, ROOT)
    from src.data.basic_pitch_backend import load_labeler
    from basic_pitch.inference import run_inference
    labeler = load_labeler()
    with open(os.path.join(A1_MEASURES, "melodi.json"), encoding="utf-8") as f:
        earlier = json.load(f)["systems"]
    melody = {"systems": {k: v for k, v in earlier.items() if k != "vae_tavan"}}
    files = sorted(glob.glob(os.path.join(args.kesitler, "zincir", "*.wav")))[:args.limit]
    if not files:
        raise SystemExit("melodi_olc: no zincir clips")
    rows = []
    for f in files:
        out = run_inference(f, labeler)
        rows.append({"system": "zincir", "clip": os.path.basename(f), **measures(out["note"], out["onset"], TRUE_FPS)})
    keys = [k for k in rows[0] if k not in ("system", "clip")]
    melody["systems"]["zincir"] = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    melody["_kaynak"] = "zincir computed here; the other systems copied from asama1_seslestirici/olcumler/melodi.json"
    s = melody["systems"]["zincir"]
    log(f"melodi_olc: zincir ({len(files)}): nota {s['nota_orani']:.3f}, baslangic/s {s['baslangic_hizi']:.2f}, "
        f"entropi {s['perde_entropisi']:.3f}, ton {s['ton_netligi']:.3f}")
    os.makedirs(args.cikti, exist_ok=True)
    with open(os.path.join(args.cikti, "melodi.json"), "w", encoding="utf-8") as f:
        json.dump(melody, f, indent=2)
    with open(os.path.join(args.cikti, "melodi_kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
