"""One track with the two-stage chain (experiments/iki_asamali_zincir): composer (asama2 best.pt) writes a note roll for
the style, the frozen sesleştirici (asama1 best.pt) renders it; called by app/studio.py.

Same setting as the stage-2 listening (asama2_besteci/kod/uret.py): config sample settings, 30 s window, kept 5-25 s
(20 s, 48 kHz mono); the roll and the audio use the same seed.
Writes <out>/zincir.wav, <out>/rulo.npy (uint8, 750 x 88) and <out>/info.json; prints "STAGE <text>" lines for the page.
Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python app/zincir_uret.py --style jazz --seed 0 --out <dir>
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP2 = os.path.join(ROOT, "experiments", "iki_asamali_zincir", "asama2_besteci")
sys.path.insert(0, os.path.join(EXP2, "kod"))


def stage(text):
    print(f"STAGE {text}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--style", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    os.chdir(ROOT)

    stage("Model yükleniyor")
    started = time.time()
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from ortak2 import VAE_RATE
    from zincir import Besteci, Seslestirici

    with open(os.path.join(EXP2, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.style not in cfg["styles"]:
        raise SystemExit(f"unknown style {args.style}")
    besteci = Besteci(cfg, os.path.join(EXP2, "checkpoints", "best.pt"))
    ses = Seslestirici()
    load_seconds = time.time() - started

    stage("Notalar besteleniyor")
    t0 = time.time()
    roll = besteci.compose(args.style, args.seed)
    if not torch.isfinite(roll).all():
        raise SystemExit("composer roll non-finite")
    roll = np.round(roll.cpu().numpy() * 255).astype(np.uint8)  # as uret.py: saved as uint8, rendered from that
    np.save(os.path.join(out, "rulo.npy"), roll)

    stage("Seslendiriliyor")
    wav = ses.render(args.style, torch.from_numpy(roll.astype(np.float32) / 255.0), args.seed)
    if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-3:
        raise SystemExit("silent or non-finite output")
    sf.write(os.path.join(out, "zincir.wav"), np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
    with open(os.path.join(out, "info.json"), "w", encoding="utf-8") as f:
        json.dump({"engine": "zincir", "style": args.style, "seed": args.seed, "seconds": len(wav) / VAE_RATE,
                   "besteci_step": besteci.step, "seslestirici_step": ses.step,
                   "besteci_steps": cfg["sample"]["steps"], "besteci_cfg": cfg["sample"]["cfg_scale"],
                   "load_seconds": round(load_seconds, 1), "generate_seconds": round(time.time() - t0, 1)},
                  f, indent=2, ensure_ascii=False)
    stage("Tamamlandı")


if __name__ == "__main__":
    main()
