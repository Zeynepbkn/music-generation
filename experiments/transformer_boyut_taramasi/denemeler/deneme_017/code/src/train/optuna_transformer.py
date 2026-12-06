"""Optuna search over the Transformer's size (experiments/transformer_boyut_taramasi).

Each trial is a SHORT run of src/train/train_transformer.py (the unchanged training code, started as a subprocess)
with one combination of width, depth, dropout and learning rate; everything else comes from --base-config. The trial
reports its validation loss at every validation step; Optuna's MedianPruner stops trials that are clearly worse than
the median of earlier trials at the same step. The objective is the lowest validation loss of the trial.

Short-run rankings can change in a full run, so the search only picks candidates: the best two are then trained in
full and compared by ear, as in the experiment README.

Resumable: the study lives in <exp>/optuna.db; running the same command again continues it. Trials left RUNNING by an
interruption are marked FAIL. Checkpoints of finished trials are deleted (train.log, curves and config stay).
Run: python src/train/optuna_transformer.py --base-config experiments/<winner>/config.yaml --n-trials 20
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time

import optuna
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

EXP = "experiments/transformer_boyut_taramasi"
DIMS = [384, 512, 640, 768]
LAYERS = [6, 8, 12, 16]
DROPOUTS = [0.0, 0.1, 0.2, 0.3]
LRS = [1e-4, 2e-4, 3e-4, 5e-4]
CURRENT = {"dim": 512, "layers": 12, "dropout": 0.1, "lr": 3e-4}  # transformer_style10, run first as the reference
VAL_LINE = re.compile(r"VAL step (\d+) \| loss ([\d.]+) .*\| levels ([\d./]+) \|")


def count_params(base_cfg, dim, layers, dropout):
    import torch
    from src.models.transformer import MusicTransformer
    mcfg = {**base_cfg["model"], "dim": dim, "heads": dim // 64, "layers": layers, "dropout": dropout}
    with torch.device("meta"):
        model = MusicTransformer(mcfg, len(base_cfg.get("tag_vocab", [])) or 10)
    return sum(p.numel() for p in model.parameters())


def read_vals(log_path):
    if not os.path.exists(log_path):
        return []
    with open(log_path, encoding="utf-8") as f:
        return [(int(m[1]), float(m[2]), [float(x) for x in m[3].split("/")]) for m in VAL_LINE.finditer(f.read())]


def write_summary(study, path):
    rows = []
    for t in study.trials:
        rows.append({"trial": t.number, "state": t.state.name, **t.params,
                     "params_m": t.user_attrs.get("params_m"), "best_val_loss": t.value,
                     "best_level0": t.user_attrs.get("best_level0"), "last_step": t.user_attrs.get("last_step"),
                     "minutes": t.user_attrs.get("minutes"), "note": t.user_attrs.get("note", "")})
    fields = ["trial", "state", "dim", "layers", "dropout", "lr", "params_m", "best_val_loss", "best_level0",
              "last_step", "minutes", "note"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def make_objective(args, base_cfg):
    def objective(trial):
        dim = trial.suggest_categorical("dim", DIMS)
        layers = trial.suggest_categorical("layers", LAYERS)
        dropout = trial.suggest_categorical("dropout", DROPOUTS)
        lr = trial.suggest_categorical("lr", LRS)
        trial.set_user_attr("params_m", round(count_params(base_cfg, dim, layers, dropout) / 1e6, 1))
        name = f"deneme_{trial.number:03d}"
        out_dir = os.path.join(args.exp, "denemeler")
        run_dir = os.path.join(out_dir, name)
        os.makedirs(run_dir, exist_ok=True)
        overrides = [f"run_name={name}", f"out_dir={out_dir}", "preregistration=[]",
                     f"model.dim={dim}", f"model.heads={dim // 64}", f"model.layers={layers}", f"model.dropout={dropout}",
                     f"train.lr={lr}", f"train.max_steps={args.steps}", f"train.val_every={args.val_every}",
                     "train.patience=1000", "train.save_samples=false"]
        cmd = [sys.executable, "src/train/train_transformer.py", "--config", args.base_config, "--set", *overrides]
        start = time.time()
        with open(os.path.join(run_dir, "konsol_cikti.txt"), "w", encoding="utf-8") as out:
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        log_path = os.path.join(run_dir, "train.log")
        reported, pruned = set(), False
        try:
            while True:
                done = proc.poll() is not None
                for step, loss, levels in read_vals(log_path):
                    if step in reported:
                        continue
                    reported.add(step)
                    trial.report(loss, step)
                    trial.set_user_attr("last_step", step)
                    best0 = trial.user_attrs.get("best_level0")
                    trial.set_user_attr("best_level0", levels[0] if best0 is None else min(best0, levels[0]))
                    if trial.should_prune():
                        pruned = True
                        break
                if pruned or done:
                    break
                time.sleep(15)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            trial.set_user_attr("minutes", round((time.time() - start) / 60, 1))
            shutil.rmtree(os.path.join(run_dir, "checkpoints"), ignore_errors=True)
        if pruned:
            trial.set_user_attr("note", "pruned")
            raise optuna.TrialPruned()
        vals = read_vals(log_path)
        if proc.returncode != 0 or not vals:
            trial.set_user_attr("note", f"exit code {proc.returncode} (see konsol_cikti.txt)")
            raise RuntimeError(f"{name} failed with exit code {proc.returncode}")
        return min(loss for _, loss, _ in vals)

    return objective


BASELINE = "experiments/transformer_style10_veri3001"
CANDIDATE = "experiments/transformer_style10_ton_kaydirma"


def wait_and_choose(exp, poll_s=300):
    """--base-config auto: wait until both pitch-shift runs have finished, then keep the copies only if criterion A of
    experiments/transformer_style10_ton_kaydirma/on_kayit_karar_kurali.md holds (candidate best val loss at least
    0.02 nat below the baseline's). Criterion B (listening) decides whether the copies 'worked'; it does not change
    which data setup the size search uses, since both 'worked' and 'partial' keep them."""
    def best(run):
        path = os.path.join(run, "train.log")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            m = re.search(r"finished at step \d+, best val loss ([\d.]+)", f.read())
        return float(m[1]) if m else None

    while (b := best(BASELINE)) is None or (c := best(CANDIDATE)) is None:
        time.sleep(poll_s)
    chosen = CANDIDATE if c <= b - 0.02 else BASELINE
    os.makedirs(exp, exist_ok=True)
    with open(os.path.join(exp, "veri_secimi.txt"), "w", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} taban {b:.4f} aday {c:.4f} fark {c - b:+.4f} -> {chosen}\n")
    return os.path.join(chosen, "config.yaml")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-config", required=True,
                   help="config of the run whose data setup the search keeps; 'auto' waits for the pitch-shift runs")
    p.add_argument("--exp", default=EXP)
    p.add_argument("--n-trials", type=int, default=20, help="trials to add in this call")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--val-every", type=int, default=1000)
    args = p.parse_args()
    if args.base_config == "auto":
        args.base_config = wait_and_choose(args.exp)
        print(f"base config: {args.base_config}", flush=True)

    with open(args.base_config, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    os.makedirs(args.exp, exist_ok=True)
    storage = optuna.storages.RDBStorage(f"sqlite:///{args.exp}/optuna.db")
    study = optuna.create_study(
        study_name="boyut_taramasi", storage=storage, direction="minimize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=6),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5000, interval_steps=args.val_every))
    for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING]):
        storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    if not study.trials:
        study.set_user_attr("base_config", args.base_config)
        study.enqueue_trial(CURRENT)

    summary = os.path.join(args.exp, "ozet.csv")
    study.optimize(make_objective(args, base_cfg), n_trials=args.n_trials, catch=(RuntimeError,),
                   callbacks=[lambda s, t: write_summary(s, summary)])
    write_summary(study, summary)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    for t in sorted(done, key=lambda t: t.value)[:5]:
        print(f"trial {t.number}: {t.value:.4f} {t.params} {t.user_attrs.get('params_m')}M")


if __name__ == "__main__":
    main()
