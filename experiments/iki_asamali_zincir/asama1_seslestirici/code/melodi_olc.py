"""asama1_seslestirici §6 (reported, not part of the decision): melody measures and note following, with the same
Basic Pitch labeler (packaged ICASSP 2022 ONNX model) that made the input rolls.

Melody measures (as hibrit_v2_repa/kod/melodi_olc.py) for every source of olc.py: nota_orani, baslangic_hizi,
perde_entropisi, ton_netligi.
Note following (gercek, vae_tavan, seslestirici; the 99 measurement tracks): the clip's note posteriorgram is averaged
into 25 frames/s with the time-correct pooling of nota_rulosu.py and compared with the input roll of the same 20 s (window start + 125 ... + 625):
- f1: frame-level note F1, both binarised at 0.3 (Basic Pitch's own frame threshold), counted over every (frame, key) of the clip;
- kroma_r: Pearson correlation of the two rolls folded to 12 pitch classes (frames x 12).
gercek = labeler self-consistency on a 20 s cut, vae_tavan = the ceiling through the ACE VAE.
Writes olcumler/{melodi.json, melodi_kesitler.csv, nota_takibi.json, nota_takibi_kesitler.csv}. Project environment:
    python -X utf8 experiments/iki_asamali_zincir/asama1_seslestirici/kod/melodi_olc.py"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nota_rulosu import HOP_SAMPLES, KEPT, RATE, pool, transcribe  # noqa: E402
from ortak import CUT, EXP, LATENT_FPS, MEASURE_CLIPS, MEASURES, ROLLS, ROOT, V2, Log, measure_tracks, window_start  # noqa: E402

sys.path.insert(0, ROOT)
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
KEYS_LOW = 21  # MIDI note of the first of the 88 columns
TRUE_FPS = KEPT * RATE / HOP_SAMPLES  # 86.58 frames/s of run_inference's output (nota_rulosu.py), for the onset rate


def measures(note, onset, fps):
    active = note > 0.3
    peaks = (onset[1:-1] > 0.5) & (onset[1:-1] >= onset[:-2]) & (onset[1:-1] >= onset[2:])
    pc = np.zeros(12)
    for k in range(note.shape[1]):
        pc[(KEYS_LOW + k) % 12] += (note[:, k] * active[:, k]).sum()
    if pc.sum() > 0:
        h = pc / pc.sum()
        entropy = float(-(h[h > 0] * np.log2(h[h > 0])).sum())
        clarity = float(max(np.corrcoef(np.roll(profile, shift), pc)[0, 1]
                            for profile in (MAJOR, MINOR) for shift in range(12)))
    else:
        entropy, clarity = 0.0, 0.0
    return {"nota_orani": float(active.any(1).mean()), "baslangic_hizi": float(peaks.sum() / (len(note) / fps)),
            "perde_entropisi": entropy, "ton_netligi": clarity}


def chroma(roll):
    out = np.zeros((len(roll), 12), np.float32)
    for k in range(roll.shape[1]):
        out[:, (KEYS_LOW + k) % 12] += roll[:, k]
    return out


def following(note, track):
    frames = int(round((CUT[1] - CUT[0]) * LATENT_FPS))
    first = window_start(track) + int(CUT[0] * LATENT_FPS)
    target = np.load(os.path.join(ROLLS, "validation", f"{track}.npy"), mmap_mode="r")[first:first + frames]
    target = np.asarray(target, np.float32) / 255.0
    got = pool(note, frames).astype(np.float32) / 255.0  # the time-correct pooling of nota_rulosu.py
    a, b = got > 0.3, target > 0.3
    tp, fp, fn = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    ca, cb = chroma(got).ravel(), chroma(target).ravel()
    r = float(np.corrcoef(ca, cb)[0, 1]) if ca.std() > 0 and cb.std() > 0 else 0.0
    return {"f1": f1, "kroma_r": r, "tp": tp, "fp": fp, "fn": fn}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=MEASURE_CLIPS, help="code test only: another clip root")
    p.add_argument("--cikti", default=MEASURES, help="code test only: another output folder")
    p.add_argument("--limit", type=int, help="code test only: first N clips per source")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    from src.data.basic_pitch_backend import load_labeler
    from basic_pitch.inference import run_inference
    labeler = load_labeler()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        styles = yaml.safe_load(f)["styles"]
    track_of = {m["name"]: m["track_id"] for m in measure_tracks(styles)}
    roots = {"referans": args.kesitler, "gercek": args.kesitler, "vae_tavan": args.kesitler,
             "seslestirici": args.kesitler, "hibrit_v2": os.path.join(V2, "kesitler", "olcum"),
             "sifirdan": os.path.join(V2, "kesitler", "olcum")}
    rows, follow_rows, melody, follow = [], [], {"systems": {}}, {"systems": {}}
    for system, root in roots.items():
        files = sorted(glob.glob(os.path.join(root, system, "*.wav")))[:args.limit]
        if not files:
            raise SystemExit(f"melodi_olc: no clips for {system}")
        mine, fol = [], []
        for f in files:
            out = run_inference(f, labeler)
            m = measures(out["note"], out["onset"], TRUE_FPS)
            mine.append(m)
            rows.append({"system": system, "clip": os.path.basename(f), **m})
            if system in ("gercek", "vae_tavan", "seslestirici"):
                r = following(transcribe(f, labeler), track_of[os.path.basename(f)[:-4]])
                fol.append(r)
                follow_rows.append({"system": system, "clip": os.path.basename(f), **r})
        melody["systems"][system] = {k: float(np.mean([m[k] for m in mine])) for k in mine[0]}
        s = melody["systems"][system]
        text = (f"melodi_olc: {system} ({len(files)}): nota {s['nota_orani']:.3f}, baslangic/s {s['baslangic_hizi']:.2f}, "
                f"entropi {s['perde_entropisi']:.3f}, ton {s['ton_netligi']:.3f}")
        if fol:
            follow["systems"][system] = {"f1": float(np.mean([r["f1"] for r in fol])),
                                         "kroma_r": float(np.mean([r["kroma_r"] for r in fol])), "clips": len(fol)}
            text += f"; nota takibi F1 {follow['systems'][system]['f1']:.3f}, kroma r {follow['systems'][system]['kroma_r']:.3f}"
        log(text)
    os.makedirs(args.cikti, exist_ok=True)
    for name, data in (("melodi.json", melody), ("nota_takibi.json", follow)):
        with open(os.path.join(args.cikti, name), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    for name, data in (("melodi_kesitler.csv", rows), ("nota_takibi_kesitler.csv", follow_rows)):
        with open(os.path.join(args.cikti, name), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(data[0]))
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
