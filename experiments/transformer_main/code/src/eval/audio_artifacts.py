"""Measure frame-rate buzz, token-rate pulsing and high-frequency level in generated WAV files."""
import argparse
import glob
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import welch

FRAME_HZ = 22050 / 256
TOKEN_HZ = FRAME_HZ / 8


def band_db(freqs, power, low, high):
    return 10 * np.log10(power[(freqs >= low) & (freqs < high)].mean() + 1e-12)


def peak_over_neighbours(freqs, power, centre, width=4, guard=12):
    near = (np.abs(freqs - centre) <= width)
    side = (np.abs(freqs - centre) > width) & (np.abs(freqs - centre) <= guard)
    return 10 * np.log10(power[near].max() / power[side].mean())


def analyse(path):
    audio, rate = sf.read(path, dtype="float64")
    freqs, power = welch(audio, rate, nperseg=8192)
    bass = band_db(freqs, power, 40, 250)
    level = {"tiz_2-5k": band_db(freqs, power, 2000, 5000) - bass, "tiz_5-10k": band_db(freqs, power, 5000, 10000) - bass}

    frame = 512
    env = np.sqrt(np.convolve(audio ** 2, np.ones(frame) / frame, mode="valid"))[::64]
    env_rate = rate / 64
    env_f, env_p = welch(env - env.mean(), env_rate, nperseg=min(2048, len(env)))
    return {**level, "buzz_86hz_db": peak_over_neighbours(freqs, power, FRAME_HZ),
            "pulse_10.8hz_db": peak_over_neighbours(env_f, env_p, TOKEN_HZ, width=0.6, guard=3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", help="label=glob pairs")
    args = p.parse_args()
    for group in args.groups:
        label, pattern = group.split("=", 1)
        files = sorted(glob.glob(pattern))
        if not files:
            print(f"{label}: no files")
            continue
        rows = [analyse(f) for f in files]
        print(f"{label} (n={len(files)}): " + "  ".join(f"{k}={np.mean([r[k] for r in rows]):.1f}" for k in rows[0]))


if __name__ == "__main__":
    main()
