"""Invert random log-mel excerpts with Griffin-Lim to measure the quality ceiling of the pipeline."""
import argparse
import csv
import os
import random

import librosa
import numpy as np
import soundfile as sf
import yaml

from preprocess import load_clean, log_mel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--config", default="configs/data.yaml")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        full = yaml.safe_load(f)
    cfg, gl = full["audio"], full["griffin_lim"]
    with open(cfg["report"], encoding="utf-8", newline="") as f:
        ok = {r["track_id"] for r in csv.DictReader(f) if r["status"] == "ok"}
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["track_id"] in ok]

    rng = random.Random(gl["seed"])
    styles = sorted({r["style"] for r in rows})
    picks = [rng.choice([r for r in rows if r["style"] == styles[i % len(styles)]]) for i in range(gl["clips"])]
    os.makedirs(gl["out_dir"], exist_ok=True)
    frames = int(gl["clip_s"] * cfg["sample_rate"])

    results = []
    for i, row in enumerate(picks, 1):
        clean, _ = load_clean(row["path"], cfg)
        start = max(0, (len(clean) - frames) // 2)
        clip = clean[start:start + frames]
        mel_db = log_mel(clip, cfg)
        audio = librosa.feature.inverse.mel_to_audio(
            librosa.db_to_power(mel_db), sr=cfg["sample_rate"], n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
            win_length=cfg["win_length"], fmin=cfg["fmin"], fmax=cfg["fmax"], power=2.0, n_iter=gl["n_iter"])
        audio = audio.astype(np.float32)
        again = log_mel(audio, cfg)
        n = min(mel_db.shape[1], again.shape[1])
        l1 = float(np.abs(mel_db[:, :n] - again[:, :n]).mean())
        name = f"{i:02d}_{row['style']}"
        sf.write(os.path.join(gl["out_dir"], f"{name}_original.wav"), clip, cfg["sample_rate"], subtype="PCM_16")
        sf.write(os.path.join(gl["out_dir"], f"{name}_griffinlim.wav"), np.clip(audio, -1, 1), cfg["sample_rate"], subtype="PCM_16")
        results.append({"clip": name, "track_id": row["track_id"], "mel_l1_db": round(l1, 3)})
        print(results[-1], flush=True)

    with open(os.path.join(gl["out_dir"], "griffin_lim_report.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"mean_mel_l1_db={np.mean([r['mel_l1_db'] for r in results]):.3f}")


if __name__ == "__main__":
    main()
