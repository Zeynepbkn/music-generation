"""Every experiment keeps everything it made in experiments/<name>/:

    config.yaml           the experiment's settings (what to edit and rerun)
    config_resolved.yaml  what training actually used: overrides, tag list, git hash, torch version
    code/                 src/ and configs/ as they were when training started
    train.log             every training and validation line
    curves/               train_curves.csv and val_curves.csv, refreshed at every validation
    checkpoints/          best.pt and last.pt
    tensorboard/          TensorBoard event files
    samples/              listening samples saved at each validation step
    diagnostics/          validation-set diagnostics: metrics.json, tracks.csv, audio, sampling/<settings>/
    listening/            blind listening sets, answer keys and ratings
    generated/            tracks generated later with this experiment's checkpoint
"""
import os
import re
import shutil

ROOT = "experiments"
LEGACY = re.compile(r"^outputs[/\\]runs[/\\]([^/\\]+)[/\\]([^/\\]+\.pt)$")


def checkpoint_path(name, file="best.pt"):
    return os.path.join(ROOT, name, "checkpoints", file)


def resolve_checkpoint(path):
    """Checkpoints saved before the move to experiments/ still name outputs/runs/<name>/<file>.pt in their config."""
    match = LEGACY.match(path)
    return checkpoint_path(*match.groups()) if match and not os.path.exists(path) else path


def experiment_dir(checkpoint):
    """experiments/<name>/checkpoints/best.pt -> experiments/<name>"""
    folder = os.path.dirname(os.path.abspath(checkpoint))
    return os.path.relpath(os.path.dirname(folder) if os.path.basename(folder) == "checkpoints" else folder)


def snapshot_code(run_dir):
    """Copy src/ and configs/ once, when the experiment starts, so it keeps the code it was trained with."""
    dst = os.path.join(run_dir, "code")
    if os.path.exists(dst):
        return
    for folder in ("src", "configs"):
        shutil.copytree(folder, os.path.join(dst, folder), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
