"""acik_ortuk_karsilastirma §6: note measures on the test set (reported only), with the Basic Pitch labeler and the
time-correct pooling that made every roll (asama1_seslestirici/kod/nota_rulosu.py: transcribe + pool, 25 frames/s).

Every clip (kept 20 s) -> its roll R_out (500 x 88). Note events of a roll: runs above 0.3 (Basic Pitch's frame
threshold) of at least 2 frames (80 ms).
1. Note following (the systems that were given notes), output roll against the input roll of the same 20 s:
   gercek, vae_tavan, seslestirici -> the test track's own roll; zincir -> the composer's roll (rulolar/olcum/).
   - nota_f1: note-level F1, onset only, tolerance 50 ms (mir_eval.transcription, offset_ratio=None; as Hawthorne
     et al. 2022 and Maman et al. 2025 report onset F1);
   - kare_f1: frame-level F1 over (frame, key), both binarised at 0.3 (the earlier note-following measure);
   - kroma_dogruluk: frames where both rolls have a note, share with the same most active pitch class
     (melody accuracy of Music ControlNet, on rolls folded to 12 pitch classes);
   - kroma_r: Pearson correlation of the two chroma rolls (earlier measure).
2. Symbolic melody statistics of every system (Yang and Lerch 2020): per clip note count, used pitch count, pitch
   range, mean absolute pitch interval, mean inter-onset interval, polyphony (mean active keys on frames with a
   note), pitch-class entropy; per feature the overlapping area (OA) of the system's distribution (Gaussian KDE)
   with gercek's. gercek's own OA row = half A vs half B.
Writes olcumler/{nota.json, nota_kesitler.csv}. Project environment:
    python -X utf8 experiments/acik_ortuk_karsilastirma/kod/nota_olc.py"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import sys

import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import A1, CUT, LATENT_FPS, MEASURE_CLIPS, MEASURES, ROOT, ZINCIR_ROLLS, Log, roll_file, window_start  # noqa: E402

sys.path.insert(0, ROOT)
SYSTEMS = ("gercek", "vae_tavan", "seslestirici", "zincir", "v2b", "v2", "sifirdan")
FOLLOW = ("gercek", "vae_tavan", "seslestirici", "zincir")
KEYS_LOW, THRESHOLD, MIN_FRAMES = 21, 0.3, 2
FRAMES = int(round((CUT[1] - CUT[0]) * LATENT_FPS))  # 500
FIRST = int(CUT[0] * LATENT_FPS)  # 125: first kept frame of the 30 s window


def events(roll):
    """(onset s, offset s, MIDI) of the runs above THRESHOLD of at least MIN_FRAMES frames."""
    out = []
    active = np.asarray(roll) > THRESHOLD
    for k in range(active.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[False, active[:, k], False].astype(np.int8)))
        out += [(a / LATENT_FPS, b / LATENT_FPS, KEYS_LOW + k) for a, b in zip(edges[::2], edges[1::2])
                if b - a >= MIN_FRAMES]
    return sorted(out)


def chroma(roll):
    out = np.zeros((len(roll), 12), np.float32)
    for k in range(roll.shape[1]):
        out[:, (KEYS_LOW + k) % 12] += roll[:, k]
    return out


def following(got, target):
    import mir_eval
    a, b = got > THRESHOLD, target > THRESHOLD
    tp, fp, fn = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())
    frame_f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    ca, cb = chroma(got), chroma(target)
    both = a.any(1) & b.any(1)
    acc = float((ca[both].argmax(1) == cb[both].argmax(1)).mean()) if both.any() else 0.0
    r = float(np.corrcoef(ca.ravel(), cb.ravel())[0, 1]) if ca.std() > 0 and cb.std() > 0 else 0.0
    est, ref = events(got), events(target)
    if est and ref:
        hz = lambda e: np.array([440.0 * 2 ** ((m - 69) / 12) for _, _, m in e])  # noqa: E731
        iv = lambda e: np.array([[s, max(t, s + 1e-3)] for s, t, _ in e])  # noqa: E731
        _, _, note_f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
            iv(ref), hz(ref), iv(est), hz(est), onset_tolerance=0.05, offset_ratio=None)
    else:
        note_f1 = 1.0 if not est and not ref else 0.0
    return {"nota_f1": float(note_f1), "kare_f1": frame_f1, "kroma_dogruluk": acc, "kroma_r": r}


def features(roll):
    ev = events(roll)
    active = roll > THRESHOLD
    pc = np.zeros(12)
    for k in range(roll.shape[1]):
        pc[(KEYS_LOW + k) % 12] += active[:, k].sum()
    h = pc / pc.sum() if pc.sum() else pc
    pitches = [m for _, _, m in ev]
    onsets = sorted({s for s, _, _ in ev})
    frames_with = active.any(1)
    return {"nota_sayisi": float(len(ev)), "perde_sayisi": float(len(set(pitches))),
            "perde_araligi": float(max(pitches) - min(pitches)) if pitches else 0.0,
            "perde_araligi_ort": float(np.mean(np.abs(np.diff(pitches)))) if len(pitches) > 1 else 0.0,
            "ioi_ort": float(np.mean(np.diff(onsets))) if len(onsets) > 1 else 0.0,
            "cok_seslilik": float(active[frames_with].sum(1).mean()) if frames_with.any() else 0.0,
            "perde_sinifi_entropisi": float(-(h[h > 0] * np.log2(h[h > 0])).sum())}


def overlap(a, b):
    """Overlapping area of two 1-D samples (Gaussian KDE on a common grid); degenerate samples -> histogram."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if hi == lo:
        return 1.0
    grid = np.linspace(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), 1000)
    try:
        pa, pb = gaussian_kde(a)(grid), gaussian_kde(b)(grid)
    except (np.linalg.LinAlgError, ValueError):
        edges = np.linspace(lo, hi, 21)
        ha, hb = np.histogram(a, edges)[0] / len(a), np.histogram(b, edges)[0] / len(b)
        return float(np.minimum(ha, hb).sum())
    return float(np.trapezoid(np.minimum(pa, pb), grid))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=MEASURE_CLIPS, help="code test only: another clip root")
    p.add_argument("--rulolar", default=os.path.join(ZINCIR_ROLLS, "olcum"), help="code test only: composer rolls")
    p.add_argument("--hedef-bolum", default="test", help="code test only: split of the input rolls")
    p.add_argument("--cikti", default=MEASURES, help="code test only: another output folder")
    p.add_argument("--limit", type=int, help="code test only: first N clips per system")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    spec = importlib.util.spec_from_file_location("a1_nota_rulosu", os.path.join(A1, "kod", "nota_rulosu.py"))
    nr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nr)
    from src.data.basic_pitch_backend import load_labeler
    labeler = load_labeler()
    rows, feats, follow = [], {}, {}
    for system in SYSTEMS:
        files = sorted(glob.glob(os.path.join(args.kesitler, system, "*.wav")))[:args.limit]
        if not files:
            raise SystemExit(f"nota_olc: no clips for {system}")
        feats[system], fol = [], []
        for f in files:
            name = os.path.basename(f)[:-4]
            got = nr.pool(nr.transcribe(f, labeler), FRAMES).astype(np.float32) / 255.0
            fe = features(got)
            feats[system].append(fe)
            row = {"system": system, "clip": name, **fe}
            if system in FOLLOW:
                if system == "zincir":
                    target = np.load(os.path.join(args.rulolar, f"{name}.npy"))[FIRST:FIRST + FRAMES]
                else:
                    start = window_start(name, args.hedef_bolum) + FIRST
                    target = np.load(roll_file(name, args.hedef_bolum), mmap_mode="r")[start:start + FRAMES]
                r = following(got, np.asarray(target, np.float32) / 255.0)
                row.update(r)
                fol.append(r)
            rows.append(row)
        if fol:
            follow[system] = {k: float(np.mean([r[k] for r in fol])) for k in fol[0]}
            follow[system]["clips"] = len(fol)
            log(f"nota_olc: {system}: nota F1 {follow[system]['nota_f1']:.3f}, kare F1 {follow[system]['kare_f1']:.3f}, "
                f"kroma doğruluk {follow[system]['kroma_dogruluk']:.3f}")
    names = list(feats["gercek"][0])
    real = feats["gercek"]
    oa = {"gercek": {k: overlap([r[k] for r in real[0::2]], [r[k] for r in real[1::2]]) for k in names}}
    for system in SYSTEMS[1:]:
        oa[system] = {k: overlap([r[k] for r in feats[system]], [r[k] for r in real]) for k in names}
        log(f"nota_olc: {system}: OA ort {np.mean(list(oa[system].values())):.3f}")
    means = {s: {k: float(np.mean([r[k] for r in feats[s]])) for k in names} for s in SYSTEMS}
    os.makedirs(args.cikti, exist_ok=True)
    with open(os.path.join(args.cikti, "nota.json"), "w", encoding="utf-8") as f:
        json.dump({"following": follow, "oa": oa, "feature_means": means,
                   "settings": {"threshold": THRESHOLD, "min_frames": MIN_FRAMES, "onset_tolerance_s": 0.05}}, f, indent=2)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("system", "clip"), k))
    with open(os.path.join(args.cikti, "nota_kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
