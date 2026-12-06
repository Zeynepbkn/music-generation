"""Turn every experiment's train.log into its curves/*.csv, and its diagnostics into tables comparing experiments."""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.experiments import ROOT  # noqa: E402

TRAIN = re.compile(r"\[vqvae\] step (\d+)/\d+ \| loss ([\d.]+) \| commit ([\d.]+) \| perplexity (\d+) \| code_use (\d+)% \| ([\d.]+) it/s")
VAL = re.compile(r"\[vqvae\] VAL step (\d+) \| loss ([\d.]+) \| L1 ([\d.]+) dB \| perplexity (\d+) \| code_use (\d+)%")
TRAIN_COLUMNS = ["run", "step", "train_loss", "commit_loss", "perplexity", "code_usage_pct", "steps_per_s"]
VAL_COLUMNS = ["run", "step", "val_loss", "val_l1_db", "perplexity", "code_usage_pct"]
RENDER_TRAIN = re.compile(r"\[renderer\] step (\d+)/\d+ \| loss ([\d.]+) \| ([\d.]+) it/s")
RENDER_VAL = re.compile(r"\[renderer\] VAL step (\d+) \| loss ([\d.]+) \| L1 ([\d.]+) dB \| frame_ratio ([\d.]+)")
RENDER_TRAIN_COLUMNS = ["run", "step", "train_loss", "steps_per_s"]
RENDER_VAL_COLUMNS = ["run", "step", "val_loss", "sampled_l1_db", "sampled_frame_ratio"]
TRANS_TRAIN = re.compile(r"\[transformer\] step (\d+)/\d+ \| loss ([\d.]+) \| ([\d.]+) it/s")
TRANS_VAL = re.compile(r"\[transformer\] VAL step (\d+) \| loss ([\d.]+) \| perplexity (\d+) \| uncond ([\d.]+) \| "
                       r"cond_gain (-?[\d.]+) \| accuracy ([\d.]+) \| levels ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)")
TRANS_TRAIN_COLUMNS = ["run", "step", "train_loss", "steps_per_s"]
TRANS_VAL_COLUMNS = ["run", "step", "val_loss", "perplexity", "uncond_loss", "cond_gain", "accuracy",
                     "level0_loss", "level1_loss", "level2_loss", "level3_loss"]
VOCOS_TRAIN = re.compile(r"\[vocos\] step (\d+)/\d+ \| mel ([\d.]+) \| g ([\d.]+) \| fm ([\d.]+) \| d ([\d.]+) \| ([\d.]+) it/s")
VOCOS_VAL = re.compile(r"\[vocos\] VAL step (\d+) \| mel_l1 ([\d.]+) dB \| stft ([\d.]+)")
VOCOS_TRAIN_COLUMNS = ["run", "step", "mel_loss", "gen_loss", "feature_matching", "disc_loss", "steps_per_s"]
VOCOS_VAL_COLUMNS = ["run", "step", "val_mel_l1_db", "val_stft_distance"]
_L3 = r"([\d.]+)/([\d.]+)/([\d.]+)"
FINE_TRAIN = re.compile(r"\[fine\] step (\d+)/\d+ \| loss ([\d.]+) \| ([\d.]+) it/s")
FINE_VAL = re.compile(rf"\[fine\] VAL step (\d+) \| loss ([\d.]+) \| levels {_L3} \| full_mask {_L3} \| accuracy {_L3}")
FINE_TRAIN_COLUMNS = ["run", "step", "train_loss", "steps_per_s"]
FINE_VAL_COLUMNS = ["run", "step", "val_loss_mean", "level1_loss", "level2_loss", "level3_loss",
                    "level1_full_mask_loss", "level2_full_mask_loss", "level3_full_mask_loss",
                    "level1_accuracy", "level2_accuracy", "level3_accuracy"]
CAUSAL_TRAIN = re.compile(r"\[finecausal\] step (\d+)/\d+ \| loss ([\d.]+) \| ([\d.]+) it/s")
CAUSAL_VAL = re.compile(rf"\[finecausal\] VAL step (\d+) \| loss ([\d.]+) \| levels {_L3} \| accuracy ([\d.]+)")
CAUSAL_VAL_COLUMNS = ["run", "step", "val_loss", "level1_loss", "level2_loss", "level3_loss", "accuracy"]


CURVES = {"vqvae": ((TRAIN, TRAIN_COLUMNS), (VAL, VAL_COLUMNS)),
          "renderer": ((RENDER_TRAIN, RENDER_TRAIN_COLUMNS), (RENDER_VAL, RENDER_VAL_COLUMNS)),
          "transformer": ((TRANS_TRAIN, TRANS_TRAIN_COLUMNS), (TRANS_VAL, TRANS_VAL_COLUMNS)),
          "vocos": ((VOCOS_TRAIN, VOCOS_TRAIN_COLUMNS), (VOCOS_VAL, VOCOS_VAL_COLUMNS)),
          "fine_filler": ((FINE_TRAIN, FINE_TRAIN_COLUMNS), (FINE_VAL, FINE_VAL_COLUMNS)),
          "fine_causal": ((CAUSAL_TRAIN, FINE_TRAIN_COLUMNS), (CAUSAL_VAL, CAUSAL_VAL_COLUMNS))}


def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def export_curves(run_dir):
    """train.log of one experiment -> its curves/train_curves.csv and curves/val_curves.csv; returns the model kind."""
    with open(os.path.join(run_dir, "train.log"), encoding="utf-8") as f:
        text = f.read()
    run = os.path.basename(os.path.normpath(run_dir))
    for kind, curves in CURVES.items():
        found = [[(run, *m) for m in pattern.findall(text)] for pattern, _ in curves]
        if any(found):
            os.makedirs(os.path.join(run_dir, "curves"), exist_ok=True)
            for name, (_, columns), rows in zip(("train_curves.csv", "val_curves.csv"), curves, found):
                write_csv(os.path.join(run_dir, "curves", name), columns, rows)
            return kind
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiments-dir", default=ROOT)
    p.add_argument("--out-dir", default="results", help="tables that compare experiments")
    args = p.parse_args()

    summaries = collections.defaultdict(list)
    for log_path in sorted(glob.glob(os.path.join(args.experiments_dir, "*", "train.log"))):
        run_dir = os.path.dirname(log_path)
        kind = export_curves(run_dir)
        metrics = os.path.join(run_dir, "diagnostics", "metrics.json")
        if kind and os.path.exists(metrics):
            with open(metrics, encoding="utf-8") as f:
                summary = json.load(f)
            summaries[kind].append({"run": os.path.basename(run_dir),
                                    **{k: v for k, v in summary.items() if not isinstance(v, (dict, list))}})
    os.makedirs(args.out_dir, exist_ok=True)
    for kind, rows in summaries.items():
        columns = list(dict.fromkeys(c for r in rows for c in r))
        write_csv(os.path.join(args.out_dir, f"{kind}_run_summary.csv"), columns, [[r.get(c, "") for c in columns] for r in rows])
    print({kind: [r["run"] for r in rows] for kind, rows in summaries.items()})


if __name__ == "__main__":
    main()
