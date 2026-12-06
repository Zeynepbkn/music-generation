"""Turn every run's train.log and diagnostics into CSV files for tables and figures."""
import argparse
import csv
import glob
import json
import os
import re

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


def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="outputs/runs")
    p.add_argument("--out-dir", default="results/vqvae")
    p.add_argument("--renderer-out-dir", default="results/renderer")
    p.add_argument("--transformer-out-dir", default="results/transformer")
    args = p.parse_args()

    train_rows, val_rows, render_train, render_val, trans_train, trans_val = [], [], [], [], [], []
    for log_path in sorted(glob.glob(os.path.join(args.runs_dir, "*", "train.log"))):
        run = os.path.basename(os.path.dirname(log_path))
        with open(log_path, encoding="utf-8") as f:
            text = f.read()
        train_rows += [(run, *match) for match in TRAIN.findall(text)]
        val_rows += [(run, *match) for match in VAL.findall(text)]
        render_train += [(run, *match) for match in RENDER_TRAIN.findall(text)]
        render_val += [(run, *match) for match in RENDER_VAL.findall(text)]
        trans_train += [(run, *match) for match in TRANS_TRAIN.findall(text)]
        trans_val += [(run, *match) for match in TRANS_VAL.findall(text)]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.renderer_out_dir, exist_ok=True)
    os.makedirs(args.transformer_out_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, "train_curves.csv"), TRAIN_COLUMNS, train_rows)
    write_csv(os.path.join(args.out_dir, "val_curves.csv"), VAL_COLUMNS, val_rows)
    write_csv(os.path.join(args.renderer_out_dir, "train_curves.csv"), RENDER_TRAIN_COLUMNS, render_train)
    write_csv(os.path.join(args.renderer_out_dir, "val_curves.csv"), RENDER_VAL_COLUMNS, render_val)
    write_csv(os.path.join(args.transformer_out_dir, "train_curves.csv"), TRANS_TRAIN_COLUMNS, trans_train)
    write_csv(os.path.join(args.transformer_out_dir, "val_curves.csv"), TRANS_VAL_COLUMNS, trans_val)

    count = 0
    for out_dir in (args.out_dir, args.renderer_out_dir):
        summaries = []
        for path in sorted(glob.glob(os.path.join(out_dir, "diagnostics", "*", "metrics.json"))):
            with open(path, encoding="utf-8") as f:
                summaries.append({"run": os.path.basename(os.path.dirname(path)), **json.load(f)})
        if summaries:
            columns = list(summaries[0])
            write_csv(os.path.join(out_dir, "run_summary.csv"), columns, [[s[c] for c in columns] for s in summaries])
        count += len(summaries)
    print(f"train points={len(train_rows) + len(render_train) + len(trans_train)} "
          f"val points={len(val_rows) + len(render_val) + len(trans_val)} "
          f"runs with diagnostics={count}")


if __name__ == "__main__":
    main()
