"""Rebuilds the test piano rolls (the data/cache copies of 8 Dec 2026 were cleaned) with the original transcribe + pool.
The number of latent frames, formerly read from the VAE latents, is samples at 48 kHz // 1920. dogrula.py checks the
result against the per-clip values saved on 8 Dec."""
import argparse
import math
import os
import sys

import numpy as np
import soundfile as sf
from ortak_r import ROOT, roll_file, test_rows

ap = argparse.ArgumentParser()
ap.add_argument("--parca", default="0/1")
i, n = map(int, ap.parse_args().parca.split("/"))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import importlib.util  # noqa: E402
from ortak import A1  # noqa: E402
spec = importlib.util.spec_from_file_location("nr", os.path.join(A1, "kod", "nota_rulosu.py"))
nr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nr)
from src.data.basic_pitch_backend import load_labeler  # noqa: E402
lab = load_labeler()
os.makedirs(os.path.dirname(roll_file("x")), exist_ok=True)
for r in sorted(test_rows(), key=lambda r: float(r["duration"]))[i::n]:
    t = roll_file(r["track_id"])
    if os.path.exists(t):
        continue
    if r["path"].endswith(".mp3"):  # the header overstates the length of some mp3 files: count decoded samples
        import librosa
        frames = librosa.load(r["path"], sr=48000, mono=False)[0].shape[-1] // 1920
    else:
        info = sf.info(r["path"])
        frames = math.ceil(info.frames * 48000 / info.samplerate) // 1920
    np.save(t + ".tmp.npy", nr.pool(nr.transcribe(r["path"], lab), frames))
    os.replace(t + ".tmp.npy", t)
print("done")
