"""Compute global and per-band log-mel mean and std on the train split only."""
import argparse
import csv
import os

import numpy as np
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--config", default="configs/data.yaml")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        full = yaml.safe_load(f)
    audio, cfg = full["audio"], full["split"]
    with open(args.manifest, encoding="utf-8", newline="") as f:
        ids = [r["track_id"] for r in csv.DictReader(f) if r["split"] == "train"]

    count = 0
    total = np.zeros(audio["n_mels"], dtype=np.float64)
    squares = np.zeros(audio["n_mels"], dtype=np.float64)
    for track_id in ids:
        mel = np.load(os.path.join(audio["mel_dir"], f"{track_id}.npy")).astype(np.float64)
        count += mel.shape[1]
        total += mel.sum(axis=1)
        squares += (mel ** 2).sum(axis=1)

    band_mean = total / count
    band_std = np.sqrt(squares / count - band_mean ** 2)
    mean = float(total.sum() / (count * audio["n_mels"]))
    std = float(np.sqrt(squares.sum() / (count * audio["n_mels"]) - mean ** 2))
    np.savez(cfg["stats_path"], mean=mean, std=std, band_mean=band_mean, band_std=band_std,
             frames=count, tracks=len(ids))
    print(f"tracks={len(ids)} frames={count} mean={mean:.3f} std={std:.3f} "
          f"band_std_min={band_std.min():.3f} band_std_max={band_std.max():.3f}")


if __name__ == "__main__":
    main()
