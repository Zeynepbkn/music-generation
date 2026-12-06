"""Shared by uret_pq.py and olc_karar.py (../on_kayit.md §2): conditions, altered rolls, log. numpy + stage-1 ortak only."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OK = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(OK, "..", "..", "asama1_seslestirici", "kod"))
from ortak import ROLLS, WINDOW, window_start  # noqa: E402

SHIFTS = (-6, -4, -2, 2, 4, 6)
CONDITIONS = ["tekrar"] + [f"kaydir_{s:+d}" for s in SHIFTS] + ["keskin"]
LOG = os.path.join(OK, "on_kontrol.log")


def log(text):
    print(text, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")


def altered_roll(track, condition):
    """uint8 roll window of the condition; 'tekrar' (and taban) = unaltered."""
    start = window_start(track)
    r = np.asarray(np.load(os.path.join(ROLLS, "validation", f"{track}.npy"), mmap_mode="r")[start:start + WINDOW])
    if condition in ("tekrar", "taban"):
        return r
    if condition == "keskin":
        return np.where(r / 255.0 > 0.3, 255, 0).astype(np.uint8)
    s = int(condition.split("_")[1])
    out = np.full_like(r, r.min())
    if s > 0:
        out[:, s:] = r[:, :-s]
    else:
        out[:, :s] = r[:, -s:]
    return out
