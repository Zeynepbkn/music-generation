"""Shared paths, note events and melody measures of revizyon_analizleri (no training, existing clips and rolls)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT = os.path.join(ROOT, "experiments", "revizyon_analizleri")
ANA = os.path.join(ROOT, "experiments", "acik_ortuk_karsilastirma")
sys.path.insert(0, os.path.join(ANA, "kod"))
from ortak import measure_jobs, roll_file, test_rows, window_start  # noqa: E402,F401

OLCUM = os.path.join(OUT, "olcumler")
TRANS = os.path.join(OUT, "transkripsiyon")  # Basic Pitch rolls of clips: <set>/<system>/<name>.npy (500 x 88 uint8)
BOZUK = os.path.join(OUT, "kesitler")  # A3 clips: <condition>/<track_id>.wav
BOZUK_RULO = os.path.join(OUT, "rulolar")  # A3 input rolls: <condition>/<track_id>.npy (750 x 88 uint8)
SYSTEMS = ("gercek", "vae_tavan", "seslestirici", "zincir", "v2b", "v2", "sifirdan")
CONDITIONS_A3 = ("sahte", "sil25", "sil50", "zaman50", "zaman100", "perde25", "perde50")
FPS, THR, MINF, LOW = 25, 0.3, 2, 21
FIRST, FRAMES = 125, 500


def runs(roll, min_frames=MINF):
    """(first frame, end frame, key index) of runs above THR; the definition of nota_olc.events."""
    act, out = np.asarray(roll) > THR, []
    for k in range(act.shape[1]):
        e = np.flatnonzero(np.diff(np.r_[False, act[:, k], False].astype(np.int8)))
        out += [(int(a), int(b), k) for a, b in zip(e[::2], e[1::2]) if b - a >= min_frames]
    return sorted(out)


def target_roll(system, name):
    """The kept 20 s of the piano roll a system was given (float, 500 x 88)."""
    if system == "zincir":
        r = np.load(os.path.join(ANA, "rulolar", "olcum", f"{name}.npy"))[FIRST:FIRST + FRAMES]
    elif system in CONDITIONS_A3:
        r = np.load(os.path.join(BOZUK_RULO, system, f"{name}.npy"))[FIRST:FIRST + FRAMES]
    else:
        s = window_start(name) + FIRST
        r = np.load(roll_file(name), mmap_mode="r")[s:s + FRAMES]
    return np.asarray(r, np.float32) / 255.0


def a3_jobs():
    """10 test tracks per style, random.Random(11), with the measurement seeds of the main experiment."""
    import random
    rng, by = random.Random(11), {}
    for j in measure_jobs():
        by.setdefault(j["style"], []).append(j)
    return [j for s in sorted(by) for j in sorted(rng.sample(by[s], 10), key=lambda x: x["name"])]
