"""LoRA v2, step 2 (v2/on_kayit_v2.md): preprocessing of the validation-loss data and LoRA training with early stopping.

Side-Step has no validation loss, so this script drives its FixedLoRATrainer in-process: the trainer yields after
every epoch/checkpoint, and at each checkpoint (every 5 epochs) plus once before the first step (adapter still zero =
the base model) the validation loss is measured on v2/val_tensor with the trainer's own training_step: 4 fixed noise and
timestep draws per track (seed 1234, RNG forked so training randomness is untouched), CFG dropout off, no gradients.
Stops when the best validation loss has not improved for 3 consecutive measurements, or at 100 epochs.
Writes v2/lora/ (checkpoints, egitim.log), v2/lora/val_kaybi.csv and v2/lora/erken_durdurma.json.
Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/v2_egit.py"""
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lora_egit import COMMON, run  # noqa: E402
from ortak import ACE_DIR, LORA_TENSORS, ROOT, V2_LORA, V2_VAL_DATA, V2_VAL_TENSORS, v2_log  # noqa: E402

MAX_EPOCHS, SAVE_EVERY, PATIENCE, DRAWS, VAL_SEED = 100, 5, 3, 4, 1234
TRAIN = ["--adapter-type", "lora", "--rank", "64", "--alpha", "64", "--dropout", "0.1", "--lr", "1e-4",
         "--batch-size", "1", "--gradient-accumulation", "4", "--warmup-steps", "100", "--optimizer-type", "adamw",
         "--scheduler-type", "cosine", "--shift", "3.0", "--num-inference-steps", "8", "--cfg-ratio", "0.15",
         "--seed", "42", "--gradient-checkpointing", "--num-workers", "0"]


def preprocess(log, side_log):
    if os.path.isdir(V2_VAL_TENSORS) and any(n.endswith(".pt") for n in os.listdir(V2_VAL_TENSORS)):
        return
    run([*COMMON, "--preprocess", "--audio-dir", V2_VAL_DATA, "--dataset-json", os.path.join(V2_VAL_DATA, "dataset.json"),
         "--tensor-output", V2_VAL_TENSORS, "--max-duration", "240",
         "--dataset-dir", V2_VAL_TENSORS, "--output-dir", V2_LORA], side_log, log, "v2 preprocess validation")
    tensors = sum(n.endswith(".pt") for n in os.listdir(V2_VAL_TENSORS))
    expected = sum(n.endswith(".flac") for n in os.listdir(V2_VAL_DATA))
    if tensors < expected:  # Side-Step exits 0 even when every file fails
        raise SystemExit(f"only {tensors}/{expected} validation files preprocessed, see {side_log}")
    log(f"v2_egit: {tensors} validation tensors")


def validation_loss(module, loader):
    import torch
    decoder = module.model.decoder
    was_training = decoder.training
    keep_cfg, keep_last = module._cfg_ratio, module.last_training_loss
    module._cfg_ratio = 0.0
    decoder.eval()
    total, n = 0.0, 0
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.manual_seed(VAL_SEED)
        for batch in loader:
            for _ in range(DRAWS):
                total += float(module.training_step(batch))
                n += 1
    module._cfg_ratio, module.last_training_loss = keep_cfg, keep_last
    if was_training:
        decoder.train()
    return total / n


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--duman", action="store_true", help="smoke test: 1 epoch into v2/duman_testi (deleted afterwards)")
    cli = p.parse_args()
    os.chdir(ROOT)  # Side-Step only accepts paths under its working directory
    sys.path.insert(0, ACE_DIR)
    log = v2_log()
    out_dir = os.path.join(os.path.dirname(V2_LORA), "duman_testi") if cli.duman else V2_LORA
    max_epochs, save_every = (1, 1) if cli.duman else (MAX_EPOCHS, SAVE_EVERY)
    os.makedirs(V2_LORA, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    side_log = os.path.join(V2_LORA, "egitim.log")
    preprocess(log, side_log)
    if cli.duman:
        log("v2_egit: smoke test (1 epoch, not used for anything)")

    import torch
    from torch.utils.data import DataLoader
    from acestep.training.data_module import PreprocessedTensorDataset, collate_preprocessed_batch
    from acestep.training_v2.cli.args import build_fixed_standalone_parser
    from acestep.training_v2.cli.config_builder import build_configs
    from acestep.training_v2.cli.validation import validate_paths
    from acestep.training_v2.model_loader import load_decoder_for_training
    from acestep.training_v2.trainer_fixed import FixedLoRATrainer
    from acestep.training_v2.ui import set_plain_mode

    set_plain_mode(True)
    torch.set_float32_matmul_precision("medium")
    args = build_fixed_standalone_parser().parse_args(
        ["--plain", "--yes", *COMMON, *TRAIN, "--dataset-dir", LORA_TENSORS, "--output-dir", out_dir,
         "--epochs", str(max_epochs), "--save-every", str(save_every)])
    args.subcommand = "fixed"
    if not validate_paths(args):
        raise SystemExit("Side-Step path validation failed")
    adapter_cfg, train_cfg = build_configs(args)
    log(f"v2_egit: rank {adapter_cfg.r} alpha {adapter_cfg.alpha} lr {train_cfg.learning_rate} "
        f"max {train_cfg.max_epochs} epochs, checkpoint every {train_cfg.save_every_n_epochs}, patience {PATIENCE}")
    model = load_decoder_for_training(checkpoint_dir=train_cfg.checkpoint_dir, variant=train_cfg.model_variant,
                                      device=train_cfg.device, precision=train_cfg.precision)
    trainer = FixedLoRATrainer(model, adapter_cfg, train_cfg)
    val_loader = DataLoader(PreprocessedTensorDataset(V2_VAL_TENSORS), batch_size=1, shuffle=False, num_workers=0,
                            collate_fn=collate_preprocessed_batch)

    curve_path = os.path.join(out_dir, "val_kaybi.csv")
    curve, state = [], {"should_stop": False}
    best = {"epoch": None, "loss": float("inf")}
    since_best, last_train = 0, None

    def record(epoch, train_loss, path=""):
        nonlocal since_best
        start = time.perf_counter()
        loss = validation_loss(trainer.module, val_loader)
        curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": round(loss, 6),
                      "val_seconds": round(time.perf_counter() - start, 1), "checkpoint": os.path.relpath(path, ROOT)
                      if path else ""})
        with open(curve_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(curve[0]))
            w.writeheader()
            w.writerows(curve)
        if loss < best["loss"]:
            best.update(epoch=epoch, loss=loss)
            since_best = 0
        elif epoch > 0:
            since_best += 1
        log(f"v2_egit: epoch {epoch} val_loss {loss:.5f} (best {best['loss']:.5f} @ {best['epoch']}, "
            f"no improvement for {since_best})")
        if since_best >= PATIENCE:
            state["should_stop"] = True
            log(f"v2_egit: early stop after epoch {epoch}")

    with open(side_log, "a", encoding="utf-8") as out:
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} v2 train\n")
        for update in trainer.train(training_state=state):
            out.write(update.msg + "\n")
            out.flush()
            if update.kind == "fail":
                raise SystemExit(f"training failed: {update.msg}")
            if update.kind == "info" and update.msg.startswith("[OK] Loaded") and not curve:
                record(0, "")  # adapter injected but still zero: the base model
            elif update.kind == "epoch":
                last_train = round(update.loss, 6)
            elif update.kind == "checkpoint":
                record(update.epoch, last_train, update.checkpoint_path)

    if cli.duman:
        import shutil
        log(f"v2_egit: smoke test ok, val losses {[row['val_loss'] for row in curve]}")
        shutil.rmtree(out_dir, ignore_errors=True)
        return
    if best["epoch"] in (None, 0):
        log("v2_egit: best validation loss at epoch 0 (base model); b = 5 by the pre-registered rule")
    b = best["epoch"] or 5
    summary = {"best_epoch": best["epoch"], "b": b, "best_val_loss": best["loss"],
               "stopped_early": state["should_stop"], "last_epoch": curve[-1]["epoch"], "curve": curve}
    with open(os.path.join(V2_LORA, "erken_durdurma.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"v2_egit: done, b = {b}, last checkpoint epoch {curve[-1]['epoch']}")


if __name__ == "__main__":
    main()
