"""A5: note following scored with a transcriber that no part of the study used (YourMT3+, YPTF.MoE+Multi, noPS). The clip
and the original recording of the same 20 s are both transcribed by YourMT3+; pitched notes only, all instruments merged.
gercek is the reference itself, so vae_tavan and seslestirici are scored against notes Basic Pitch never saw. The
cascade has no recording, hence no such reference, and is left out.
Tracks: the 100 of A3 (10 per style).
    python -X utf8 experiments/revizyon_analizleri/kod/ymt3.py --parca 0/2 [--limit N]"""
import argparse
import json
import os
import sys
import time

from ortak_r import ANA, OUT, ROOT, a3_jobs

ap = argparse.ArgumentParser()
ap.add_argument("--parca", default="0/1")
ap.add_argument("--limit", type=int)
a = ap.parse_args()
i, n = map(int, a.parca.split("/"))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from src.eval.compare_yourmt3 import midi_events  # noqa: E402  (adds .deps to the path)
import soundfile as sf  # noqa: E402
from mt3_infer import load_model  # noqa: E402
import torch  # noqa: E402
m = load_model("yourmt3", device="cuda", auto_download=False)
todo = [(s, j["name"]) for j in a3_jobs() for s in
        ("gercek", "vae_tavan", "seslestirici")][i::n][:a.limit]
t = time.time()
for s, name in todo:
    out = f"{OUT}/ymt3/{s}/{name}.json"
    if os.path.exists(out):
        continue
    os.makedirs(os.path.dirname(out), exist_ok=True)
    y, sr = sf.read(f"{ANA}/kesitler/olcum/{s}/{name}.wav", dtype="float32")
    ev = midi_events(m.transcribe(y, sr=sr), len(y) / sr)
    json.dump([[round(e["start"], 3), round(e["end"], 3), int(e["midi"])] for e in ev], open(out, "w"))
print("done", len(todo), round(time.time() - t, 1), "s")
