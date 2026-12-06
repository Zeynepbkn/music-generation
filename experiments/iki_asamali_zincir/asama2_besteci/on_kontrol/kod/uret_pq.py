"""Stage 2 pre-check (../on_kayit.md §2-§3), ACE environment: sesleştirici clips from altered rolls + Audiobox PQ.

Conditions over the 99 stage-1 measurement tracks (same window, 5-25 s cut, 50 steps, CFG 3):
  tekrar       unaltered roll, seed 5000 + k (seed noise band)
  kaydir_<s>   roll shifted s semitones on the 88-key axis, vacated rows = the roll's own minimum, seed 3000 + k
  keskin       roll binarised at 0.3 (0/1), seed 3000 + k
taban = the existing stage-1 seslestirici clips (seed 3000 + k), reused, not regenerated.
Writes ../kesitler/<condition>/<name>.wav (skips finished ones) and ../olcumler/pq.csv. Project root:
    tools/acestep_env/Scripts/python experiments/iki_asamali_zincir/asama2_besteci/on_kontrol/kod/uret_pq.py"""
import argparse
import csv
import hashlib
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
OK = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(OK, "..", "..", "asama1_seslestirici", "kod"))
from model import sample  # noqa: E402
from ortak import EXP, LATENTS, MEASURE_CLIPS, MEASURES, ROOT, VAE_RATE  # noqa: E402
from uret import Generators  # noqa: E402
sys.path.insert(0, HERE)
from on_ortak import CONDITIONS, altered_roll, log  # noqa: E402

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, help="code test only: first N tracks")
    p.add_argument("--cikti", default=OK, help="code test only: another output root")
    args = p.parse_args()
    os.chdir(ROOT)
    with open(os.path.join(OK, "on_kayit.md"), "rb") as f:
        log(f"on_kontrol: preregistration sha256={hashlib.sha256(f.read()).hexdigest()}")
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(LATENTS, "istatistik.json"), encoding="utf-8") as f:
        stats = json.load(f)
    with open(os.path.join(MEASURES, "olcum_parcalari.json"), encoding="utf-8") as f:
        tracks = json.load(f)[:args.limit]
    gen = Generators(cfg, stats)
    styles, s = cfg["styles"], cfg["sample"]
    for condition in CONDITIONS:
        out_dir = os.path.join(args.cikti, "kesitler", condition)
        os.makedirs(out_dir, exist_ok=True)
        new = 0
        for k, m in enumerate(tracks):
            target = os.path.join(out_dir, f"{m['name']}.wav")
            if os.path.exists(target):
                continue
            seed = m["seed"] + 2000 if condition == "tekrar" else m["seed"]  # 3000 + k -> 5000 + k
            roll = torch.from_numpy(altered_roll(m["track_id"], condition).astype(np.float32) / 255.0)[None].cuda()
            g = torch.Generator(device="cuda").manual_seed(seed)
            z = sample(gen.model, torch.tensor([styles.index(m["style"])], device="cuda"), roll,
                       cfg["model"]["latent_channels"], s["steps"], s["cfg_scale"], g)[0]
            wav = gen.decode_cut(z * gen.std + gen.mean)
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-3:
                raise SystemExit(f"on_kontrol: {condition} {m['name']} silent or non-finite")
            sf.write(target, np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
            new += 1
        log(f"on_kontrol: {condition} {len(tracks)} clips ({new} new)")
    del gen
    torch.cuda.empty_cache()

    from audiobox_aesthetics.infer import initialize_predictor
    aes = initialize_predictor()
    rows = []
    roots = {"taban": os.path.join(MEASURE_CLIPS, "seslestirici"),
             **{c: os.path.join(args.cikti, "kesitler", c) for c in CONDITIONS}}
    for condition, root in roots.items():
        files = [os.path.join(root, f"{m['name']}.wav") for m in tracks]
        for i in range(0, len(files), 8):
            batch = files[i:i + 8]
            audio = [librosa.load(f, sr=48000, mono=True)[0] for f in batch]
            q = aes.forward([{"path": torch.from_numpy(y[None].copy()), "sample_rate": 48000} for y in audio])
            rows += [{"condition": condition, "clip": os.path.basename(f)[:-4], "PQ": float(a["PQ"])}
                     for f, a in zip(batch, q)]
        log(f"on_kontrol: PQ {condition} {np.mean([r['PQ'] for r in rows if r['condition'] == condition]):.3f}")
    os.makedirs(os.path.join(args.cikti, "olcumler"), exist_ok=True)
    with open(os.path.join(args.cikti, "olcumler", "pq.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["condition", "clip", "PQ"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
