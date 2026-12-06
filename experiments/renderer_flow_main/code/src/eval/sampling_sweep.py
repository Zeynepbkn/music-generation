"""Generate with every sampling setting in a grid and collect the generation diagnostics in one table (Ç7)."""
import argparse
import itertools
import json
import os
import shutil
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.eval.transformer_diagnostics import (generation_diagnostics, load_transformer, run_name,  # noqa: E402
                                              sampling_name, style_profiles, validation_set, write_csv)
from src.generate.render import TokenRenderer  # noqa: E402

COLUMNS = ("style_correct", "js_own_style", "usage_l0", "entropy_l0", "usage_l3", "entropy_l3", "repeat_l0",
           "ngram4_repeat_l0")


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
    out_dir = sweep.get("out_dir") or os.path.join("results/transformer/diagnostics", run_name(sweep["checkpoint"]))
    wav_dir = sweep.get("wav_dir") or os.path.join("outputs/diagnostics", run_name(sweep["checkpoint"]))
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(out_dir, "sampling_sweep.yaml"))

    table = []
    grid = sweep["grid"]
    for values in itertools.product(*grid.values()):
        sampling = dict(zip(grid, values))
        name = sampling_name(sampling)
        folder = os.path.join(out_dir, "sampling", name)
        done = os.path.join(folder, "metrics.json")
        if os.path.exists(done):
            with open(done, encoding="utf-8") as f:
                summary = json.load(f)
            print(f"{name}: already done, reusing", flush=True)
        else:
            summary = generation_diagnostics(model, renderer, state, sweep["checkpoint"], rows, val_set, profiles,
                                             sampling, sweep, folder, os.path.join(wav_dir, "sampling", name), device,
                                             unconditional=sweep["unconditional"])
        row = {"setting": name, **sampling}
        for kind in ("real", "conditional"):  # the no-tag baseline exists only in some folders; see their metrics.json
            row.update({f"{kind}_{k}": summary[kind][k] for k in COLUMNS})
        table.append(row)
        write_csv(os.path.join(out_dir, "sampling_sweep.csv"), table)


if __name__ == "__main__":
    main()
