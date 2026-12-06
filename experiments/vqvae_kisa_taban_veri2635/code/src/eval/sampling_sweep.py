"""Generate with every sampling setting in a grid and collect the generation diagnostics in one table (Ç7).

Besides the token statistics, every setting's listening clips are measured for melody (pitch change, tonal clarity,
quiet frames; src/eval/audio_measures.py) and compared with the baseline setting on the same prompts (paired Wilcoxon),
because those measures follow the "melody is audible" rating (experiments/nota_degisimi_dogrulama_transformer_style10)."""
import argparse
import csv
import itertools
import json
import os
import shutil
import sys

import numpy as np
import torch
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.eval.audio_measures import MELODY  # noqa: E402
from src.eval.transformer_diagnostics import (audio_diagnostics, generation_diagnostics, load_transformer,  # noqa: E402
                                              sampling_name, style_profiles, validation_set, write_csv)
from src.experiments import experiment_dir  # noqa: E402
from src.generate.render import TokenRenderer  # noqa: E402

COLUMNS = ("style_correct", "js_own_style", "usage_l0", "entropy_l0", "usage_l3", "entropy_l3", "repeat_l0",
           "ngram4_repeat_l0")


def conditional_audio(folder):
    """track_id -> melody measures of the clips generated with tags in one setting's folder."""
    with open(os.path.join(folder, "audio.csv"), encoding="utf-8", newline="") as f:
        return {r["track_id"]: {m: float(r[m]) for m in MELODY} for r in csv.DictReader(f) if r["kind"] == "conditional"}


def against_baseline(clips, base):
    """Mean difference to the baseline setting, how many prompts went up, and the paired Wilcoxon p per measure."""
    tracks = sorted(set(clips) & set(base))
    row = {"audio_pairs": len(tracks)}
    for m in MELODY:
        x, y = np.array([base[t][m] for t in tracks]), np.array([clips[t][m] for t in tracks])
        row[f"{m}_diff"] = float((y - x).mean())
        row[f"{m}_higher"] = int((y > x).sum())
        row[f"{m}_p"] = float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/sampling_sweep.yaml")
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        sweep = yaml.safe_load(f)

    torch.set_num_threads(2)
    device = torch.device("cuda")
    model, state = load_transformer(sweep["checkpoint"], device)
    cfg = state["config"]
    rows, val_set = validation_set(cfg)
    profiles = style_profiles(load_split(cfg["data"]["manifest"], "train"), cfg["data"]["token_dir"],
                              cfg["model"]["codebook_size"])
    renderer = TokenRenderer(cfg["renderer_checkpoint"], device)
    out_dir = sweep.get("out_dir") or os.path.join(experiment_dir(sweep["checkpoint"]), "diagnostics")
    wav_dir = sweep.get("wav_dir") or out_dir
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(out_dir, "sampling_sweep.yaml"))
    measure_audio = sweep.get("audio", True)
    base_name = sampling_name(sweep["baseline"]) if measure_audio else None

    grid = sweep["grid"]
    settings = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    if base_name:  # the baseline goes first: every other setting is compared with it
        settings.sort(key=lambda s: sampling_name(s) != base_name)
    table = []
    for sampling in settings:
        name = sampling_name(sampling)
        folder = os.path.join(out_dir, "sampling", name)
        wavs = os.path.join(wav_dir, "sampling", name)
        done = os.path.join(folder, "metrics.json")
        if os.path.exists(done):
            with open(done, encoding="utf-8") as f:
                summary = json.load(f)
            print(f"{name}: already done, reusing", flush=True)
        else:
            summary = generation_diagnostics(model, renderer, state, sweep["checkpoint"], rows, val_set, profiles,
                                             sampling, sweep, folder, wavs, device,
                                             unconditional=sweep["unconditional"])
        row = {"setting": name, **sampling}
        for kind in ("real", "conditional"):  # the no-tag baseline exists only in some folders; see their metrics.json
            row.update({f"{kind}_{k}": summary[kind][k] for k in COLUMNS})
        if measure_audio:
            if "audio" not in summary:
                summary["audio"] = audio_diagnostics(folder, wavs)
            for kind in ("real", "conditional"):
                row.update({f"{kind}_{m}": summary["audio"][kind][m] for m in MELODY})
            clips = conditional_audio(folder)
            if name == base_name:
                base = clips
            row.update(against_baseline(clips, base))
            print(f"{name}: " + "  ".join(f"{m}={row[f'conditional_{m}']:.3f} ({row[f'{m}_diff']:+.3f}, "
                                          f"p={row[f'{m}_p']:.3f})" for m in MELODY), flush=True)
        table.append(row)
        write_csv(os.path.join(out_dir, "sampling_sweep.csv"), table)


if __name__ == "__main__":
    main()
