"""hibrit_v2_repa §4 melody measures (reported, not part of the decision) with the same Basic Pitch labeler as the
training targets: note and onset posteriorgrams (86 frames/s, 88 keys) of every clip in kesitler/olcum/<system>/
(gercek is written by olc.py, so run that first).
- nota_orani: share of frames with a note posterior > 0.3 (Basic Pitch's frame threshold);
- baslangic_hizi: onset peaks > 0.5 per second (local maxima in time, per key);
- perde_entropisi: entropy (bits, 0-3.58) of the pitch-class histogram (note posteriors > 0.3, folded to 12);
- ton_netligi: highest Pearson correlation of that histogram with the 24 rotated Krumhansl-Kessler key profiles.
Writes olcumler/melodi.json (system means) and olcumler/melodi_kesitler.csv. Project environment, project root:
    python -X utf8 experiments/hibrit_v2_repa/kod/melodi_olc.py"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import MEASURE_CLIPS, MEASURES, ROOT, SYSTEMS, Log  # noqa: E402

sys.path.insert(0, ROOT)
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
KEYS_LOW = 21  # MIDI note of the first of the 88 columns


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


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=MEASURE_CLIPS, help="code test only: another clip root")
    p.add_argument("--cikti", default=MEASURES, help="code test only: another output folder")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    from src.data.basic_pitch_backend import load_labeler
    from basic_pitch.constants import ANNOTATIONS_FPS
    from basic_pitch.inference import run_inference
    labeler = load_labeler()
    rows, result = [], {"systems": {}}
    for system in ("gercek", *SYSTEMS):
        files = sorted(glob.glob(os.path.join(args.kesitler, system, "*.wav")))
        if not files:
            raise SystemExit(f"melodi_olc: no clips for {system}")
        mine = []
        for f in files:
            out = run_inference(f, labeler)
            m = measures(out["note"], out["onset"], ANNOTATIONS_FPS)
            mine.append(m)
            rows.append({"system": system, "clip": os.path.basename(f), **m})
        result["systems"][system] = {k: float(np.mean([m[k] for m in mine])) for k in mine[0]}
        s = result["systems"][system]
        log(f"melodi_olc: {system} ({len(files)}): nota {s['nota_orani']:.3f}, baslangic/s {s['baslangic_hizi']:.2f}, "
            f"entropi {s['perde_entropisi']:.3f}, ton {s['ton_netligi']:.3f}")
    os.makedirs(args.cikti, exist_ok=True)
    with open(os.path.join(args.cikti, "melodi.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.cikti, "melodi_kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
