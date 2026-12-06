"""Decide from a learning-curve pair whether more training data is worth collecting.

Compares a run trained on part of the data with the same run on all of it: the gap in best validation loss, and the
melody measures of the generated clips on the same 40 prompts (the JSON of compare_transformer_audio.py, a = full,
b = part). More data is judged worth it when halving the data costs at least --loss-gap nats of validation loss, or
lowers pitch_change or chroma_clarity by at least --audio-gap with p < --alpha. Writes the numbers and the verdict to
--out. Exit code 0: the gap is small (go on with the current data); 3: data matters."""
import argparse
import csv
import json
import os


def best_val(run_dir):
    with open(os.path.join(run_dir, "curves", "val_curves.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    best = min(rows, key=lambda r: float(r["val_loss"]))
    return float(best["val_loss"]), int(best["step"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", required=True, help="experiments/<run on all data>")
    p.add_argument("--part", required=True, help="experiments/<run on part of the data>")
    p.add_argument("--audio", required=True, help="compare_transformer_audio.py JSON, a = full, b = part")
    p.add_argument("--loss-gap", type=float, default=0.03)
    p.add_argument("--audio-gap", type=float, default=0.02)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    (full_loss, full_step), (part_loss, part_step) = best_val(args.full), best_val(args.part)
    with open(args.audio, encoding="utf-8") as f:
        audio = json.load(f)
    names = audio["a"]["name"], audio["b"]["name"]
    reasons = []
    gap = part_loss - full_loss
    if gap >= args.loss_gap:
        reasons.append(f"validation loss {gap:+.4f} nats with less data (threshold {args.loss_gap})")
    measures = {}
    for m in ("pitch_change", "chroma_clarity"):
        e = audio["kinds"]["conditional"][m]
        measures[m] = {"full": e[names[0]], "part": e[names[1]], "diff": e["diff"], "p": e["p"]}
        if e["diff"] <= -args.audio_gap and e["p"] < args.alpha:
            reasons.append(f"{m} {e['diff']:+.3f} with less data (p = {e['p']:.3f})")
    verdict = "data_matters" if reasons else "small_gap"
    result = {"verdict": verdict, "reasons": reasons,
              "thresholds": {"loss_gap": args.loss_gap, "audio_gap": args.audio_gap, "alpha": args.alpha},
              "val_loss": {"full": full_loss, "full_step": full_step, "part": part_loss, "part_step": part_step,
                           "gap": gap},
              "audio_conditional": measures}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"best val loss: full {full_loss:.4f} (step {full_step}), part {part_loss:.4f} (step {part_step}), gap {gap:+.4f}")
    for m, e in measures.items():
        print(f"{m}: full {e['full']:.3f}, part {e['part']:.3f}, diff {e['diff']:+.3f}, p {e['p']:.3f}")
    print("verdict:", verdict, *reasons, sep="\n  ")
    raise SystemExit(0 if verdict == "small_gap" else 3)


if __name__ == "__main__":
    main()
