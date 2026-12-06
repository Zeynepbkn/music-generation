"""LoRA v3, step 2 (v3/on_kayit_v3.md): LoRA on every train track with early stopping.

Same settings and validation loss as v2 (v2_egit.TRAIN, v2_egit.validation_loss on v2/val_tensor); at most 20 epochs,
checkpoint + validation loss after every epoch, patience 3. Only the best checkpoint is kept on disk.
Writes v3/lora/ (checkpoints, egitim.log), v3/lora/val_kaybi.csv and v3/lora/erken_durdurma.json.
Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/v3_egit.py"""
import csv
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lora_egit import COMMON  # noqa: E402
from ortak import ACE_DIR, ROOT, V2_VAL_TENSORS, V3_LORA, V3_TENSORS, v3_log  # noqa: E402
from v2_egit import TRAIN, validation_loss  # noqa: E402

MAX_EPOCHS, SAVE_EVERY, PATIENCE = 20, 1, 3


def main():
    os.chdir(ROOT)  # Side-Step only accepts paths under its working directory
    sys.path.insert(0, ACE_DIR)
    log = v3_log()
    os.makedirs(V3_LORA, exist_ok=True)
    side_log = os.path.join(V3_LORA, "egitim.log")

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
        ["--plain", "--yes", *COMMON, *TRAIN, "--dataset-dir", V3_TENSORS, "--output-dir", V3_LORA,
         "--epochs", str(MAX_EPOCHS), "--save-every", str(SAVE_EVERY)])
    args.subcommand = "fixed"
    if not validate_paths(args):
        raise SystemExit("Side-Step path validation failed")
    adapter_cfg, train_cfg = build_configs(args)
    tensors = sum(n.endswith(".pt") for n in os.listdir(V3_TENSORS))
    log(f"v3_egit: {tensors} tensors, rank {adapter_cfg.r} alpha {adapter_cfg.alpha} lr {train_cfg.learning_rate} "
        f"max {train_cfg.max_epochs} epochs, checkpoint every {train_cfg.save_every_n_epochs}, patience {PATIENCE}")
    model = load_decoder_for_training(checkpoint_dir=train_cfg.checkpoint_dir, variant=train_cfg.model_variant,
                                      device=train_cfg.device, precision=train_cfg.precision)
    trainer = FixedLoRATrainer(model, adapter_cfg, train_cfg)
    val_loader = DataLoader(PreprocessedTensorDataset(V2_VAL_TENSORS), batch_size=1, shuffle=False, num_workers=0,
                            collate_fn=collate_preprocessed_batch)

    curve_path = os.path.join(V3_LORA, "val_kaybi.csv")
    curve, state = [], {"should_stop": False}
    best = {"epoch": None, "loss": float("inf"), "path": ""}
    since_best, last_train = 0, None

    def record(epoch, train_loss, path=""):
        nonlocal since_best
        start = time.perf_counter()
        loss = validation_loss(trainer.module, val_loader)
        curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": round(loss, 6),
                      "val_seconds": round(time.perf_counter() - start, 1),
                      "checkpoint": os.path.relpath(path, ROOT) if path else "", "time": time.strftime("%H:%M:%S")})
        with open(curve_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(curve[0]))
            w.writeheader()
            w.writerows(curve)
        if loss < best["loss"]:
            if best["path"]:
                shutil.rmtree(best["path"], ignore_errors=True)  # disk: keep only the best checkpoint
            best.update(epoch=epoch, loss=loss, path=path)
            since_best = 0
        else:
            if path and not (epoch == 1 and best["epoch"] == 0):  # epoch 1 stays as the b = 1 fallback
                shutil.rmtree(path, ignore_errors=True)
            if epoch > 0:
                since_best += 1
        log(f"v3_egit: epoch {epoch} val_loss {loss:.5f} (best {best['loss']:.5f} @ {best['epoch']}, "
            f"no improvement for {since_best})")
        if since_best >= PATIENCE:
            state["should_stop"] = True
            log(f"v3_egit: early stop after epoch {epoch}")

    with open(side_log, "a", encoding="utf-8") as out:
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} v3 train\n")
        for update in trainer.train(training_state=state):
            out.write(update.msg + "\n")
            out.flush()
            if update.kind == "fail":
                raise SystemExit(f"training failed: {update.msg}")
            if update.kind == "info" and update.msg.startswith("[OK] Loaded") and not curve:
                record(0, "")
            elif update.kind == "epoch":
                last_train = round(update.loss, 6)
            elif update.kind == "checkpoint":
                record(update.epoch, last_train, update.checkpoint_path)

    if best["epoch"] in (None, 0):
        log("v3_egit: best validation loss at epoch 0 (base model); b = 1 by the pre-registered rule")
    b = best["epoch"] or 1
    checkpoint = best["path"] or next((row["checkpoint"] for row in curve if row["epoch"] == 1), "")
    summary = {"best_epoch": best["epoch"], "b": b, "best_val_loss": best["loss"], "checkpoint": checkpoint,
               "stopped_early": state["should_stop"], "last_epoch": curve[-1]["epoch"], "curve": curve}
    with open(os.path.join(V3_LORA, "erken_durdurma.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"v3_egit: done, b = {b}, last epoch {curve[-1]['epoch']}")


if __name__ == "__main__":
    main()
