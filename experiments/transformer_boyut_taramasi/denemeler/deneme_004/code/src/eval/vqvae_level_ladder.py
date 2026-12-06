"""How much of the mel and of the pitch content a VQ-VAE keeps when its decoder gets only the first k RVQ levels.

For every validation track (centred crop, as vqvae_diagnostics.py) and k = 1..levels: L1 in dB and the chroma
correlation with the real mel (the "melodi" measure of the VQ-VAE tables). No training, no audio.
Writes diagnostics/seviye_merdiveni.json and seviye_merdiveni.csv in the experiment of the checkpoint.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import MelSegments, load_split  # noqa: E402
from src.eval.vqvae_diagnostics import chroma  # noqa: E402
from src.experiments import experiment_dir  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", help="default: experiments/<name>/diagnostics")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(experiment_dir(args.checkpoint), "diagnostics")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    model = VQVAE(cfg["model"]).to(device).eval()
    model.load_state_dict(state["model"])
    levels = cfg["model"]["rvq_levels"]

    rows = load_split(cfg["data"]["manifest"], "validation")
    data = MelSegments(rows, cfg["data"], random_crop=False)
    tracks = []
    for i, r in enumerate(rows):
        mel = data[i].unsqueeze(0).to(device)
        real = mel[0].cpu().numpy() * data.std + data.mean
        c_real = chroma(real, audio)
        row = {"track_id": r["track_id"], "style": r["style"]}
        for k in range(1, levels + 1):
            with torch.no_grad():
                out = model(mel, torch.full((1,), k, device=device))[0]
            fake = out[0].float().cpu().numpy() * data.std + data.mean
            row[f"l1_db_{k}"] = float(np.abs(real - fake).mean())
            row[f"chroma_corr_{k}"] = float(np.corrcoef(c_real.ravel(), chroma(fake, audio).ravel())[0, 1])
        tracks.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)

    with open(os.path.join(out_dir, "seviye_merdiveni.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(tracks[0]))
        w.writeheader()
        w.writerows(tracks)
    summary = {"checkpoint": args.checkpoint, "step": state["step"], "tracks": len(tracks),
               "level_dropout": cfg["model"].get("level_dropout", 0), "chroma_weight": cfg["train"].get("chroma_weight", 0)}
    for k in range(1, levels + 1):
        summary[f"levels_0-{k - 1}"] = {"l1_db": float(np.mean([t[f"l1_db_{k}"] for t in tracks])),
                                        "chroma_corr": float(np.mean([t[f"chroma_corr_{k}"] for t in tracks]))}
    with open(os.path.join(out_dir, "seviye_merdiveni.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
