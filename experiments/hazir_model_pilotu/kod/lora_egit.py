"""Step 4 of the pretrained-model pilot: Side-Step preprocessing and LoRA training on lora_veri/ (turbo, "fixed" mode).

1. Preprocess lora_veri/ (+ dataset.json) -> lora_tensor/ (VAE latents, text and condition encodings).
2. Speed test: one epoch into lora_hiz_testi/ (deleted afterwards); the wall time, model loading included, gives a
   conservative epoch time.
3. epochs = min(100, floor(8 h / epoch time)), written to uretim.log before any LoRA output exists (pre-registered).
4. The real run into lora/; checkpoints every epochs // 5, the adapter used is the final one (lora/final).
Every Side-Step line goes to lora/egitim.log. Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/lora_egit.py"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import ACE_DIR, EXP, LORA_DATA, LORA_OUT, LORA_TENSORS, ROOT, Log  # noqa: E402

BUDGET_H, MAX_EPOCHS = 8.0, 100
COMMON = ["--checkpoint-dir", os.path.join(ACE_DIR, "checkpoints"), "--model-variant", "turbo"]
TRAIN = ["--adapter-type", "lora", "--rank", "64", "--alpha", "128", "--dropout", "0.1", "--lr", "1e-4",
         "--batch-size", "1", "--gradient-accumulation", "4", "--warmup-steps", "100", "--optimizer-type", "adamw",
         "--scheduler-type", "cosine", "--shift", "3.0", "--num-inference-steps", "8", "--cfg-ratio", "0.15",
         "--seed", "42", "--gradient-checkpointing", "--num-workers", "0"]


def run(args, log_path, log, label, must_exist=None):
    """Side-Step exits 0 even when training fails, so a training run only counts when `must_exist` was written."""
    cmd = [sys.executable, os.path.join(ACE_DIR, "train.py"), "--plain", "--yes", "fixed", *args]  # no prompt, no Rich
    log(f"lora: {label}: {' '.join(cmd[1:])}")
    start = time.perf_counter()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}\n")
        f.flush()
        # cwd = project root: Side-Step only accepts paths under its working directory (acestep/training/path_safety)
        code = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": ACE_DIR})
    seconds = time.perf_counter() - start
    if code != 0 or (must_exist and not os.path.exists(must_exist)):
        raise SystemExit(f"{label} failed (exit {code}, {must_exist} exists: "
                         f"{bool(must_exist and os.path.exists(must_exist))}), see {log_path}")
    log(f"lora: {label}: done in {seconds / 60:.1f} min")
    return seconds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, help="skip the speed test and use this many epochs")
    args = p.parse_args()
    log = Log()
    os.makedirs(LORA_OUT, exist_ok=True)
    side_log = os.path.join(LORA_OUT, "egitim.log")

    done = os.path.isdir(LORA_TENSORS) and any(name.endswith(".pt") for name in os.listdir(LORA_TENSORS))
    if not done:
        run([*COMMON, "--preprocess", "--audio-dir", LORA_DATA, "--dataset-json", os.path.join(LORA_DATA, "dataset.json"),
             "--tensor-output", LORA_TENSORS, "--max-duration", "240",
             # required by the parser even though --preprocess returns before training
             "--dataset-dir", LORA_TENSORS, "--output-dir", LORA_OUT], side_log, log, "preprocess")
    tensors = sum(name.endswith(".pt") for name in os.listdir(LORA_TENSORS))
    log(f"lora: {tensors} tensor files in lora_tensor/")
    expected = sum(name.endswith(".flac") for name in os.listdir(LORA_DATA))
    if tensors < expected:  # Side-Step exits 0 even when every file fails
        raise SystemExit(f"only {tensors}/{expected} files preprocessed, see {side_log}")

    epochs = args.epochs
    if epochs is None:
        test_dir = os.path.join(EXP, "lora_hiz_testi")
        seconds = run([*COMMON, *TRAIN, "--dataset-dir", LORA_TENSORS, "--output-dir", test_dir, "--epochs", "1",
                       "--save-every", "1"], side_log, log, "speed test (1 epoch)",
                      must_exist=os.path.join(test_dir, "final"))
        shutil.rmtree(test_dir, ignore_errors=True)
        epochs = max(1, min(MAX_EPOCHS, math.floor(BUDGET_H * 3600 / seconds)))
        log(f"lora: epoch time <= {seconds / 60:.1f} min -> epochs = min({MAX_EPOCHS}, floor({BUDGET_H} h / epoch)) "
            f"= {epochs} (pre-registered rule, fixed before any LoRA output)")
    save_every = max(1, epochs // 5)
    run([*COMMON, *TRAIN, "--dataset-dir", LORA_TENSORS, "--output-dir", LORA_OUT, "--epochs", str(epochs),
         "--save-every", str(save_every)], side_log, log, f"train ({epochs} epochs)",
        must_exist=os.path.join(LORA_OUT, "final"))
    log(f"lora: final adapter -> {os.path.join(LORA_OUT, 'final')}")


if __name__ == "__main__":
    main()
