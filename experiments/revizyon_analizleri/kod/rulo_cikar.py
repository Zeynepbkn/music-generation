"""Basic Pitch rolls (500 x 88, uint8, the pooling of the main experiment) of every clip used by the revision analyses.
    python -X utf8 experiments/revizyon_analizleri/kod/rulo_cikar.py --parca 0/6"""
import argparse
import glob
import importlib.util
import os
import sys

import numpy as np
from ortak_r import ANA, BOZUK, ROOT, TRANS

ap = argparse.ArgumentParser()
ap.add_argument("--parca", default="0/1")
i, n = map(int, ap.parse_args().parca.split("/"))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from ortak import A1  # noqa: E402
spec = importlib.util.spec_from_file_location("nr", os.path.join(A1, "kod", "nota_rulosu.py"))
nr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nr)
from src.data.basic_pitch_backend import load_labeler  # noqa: E402
lab = load_labeler()
files = [(s, f) for s, root in (("olcum", f"{ANA}/kesitler/olcum"), ("dinleme", f"{ANA}/kesitler/dinleme"),
                                ("bozuk", BOZUK)) for f in sorted(glob.glob(f"{root}/*/*.wav"))][i::n]
for s, f in files:
    out = os.path.join(TRANS, s, os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-4] + ".npy")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.save(out, nr.pool(nr.transcribe(f, lab), 500))
print("done", len(files))
