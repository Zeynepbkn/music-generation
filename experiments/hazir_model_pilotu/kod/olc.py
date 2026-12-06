"""Step 6 of the pretrained-model pilot: measures on the 40 clips of every condition (support; the decision is the
listening test). Run from the project root with the project environment:
    python experiments/hazir_model_pilotu/kod/olc.py

Per clip (the 20 s window, resampled to 22,050 Hz mono): pitch_change, chroma_clarity, quiet_fraction
(src/eval/audio_measures.py). CLAP (laion/larger_clap_music, 48 kHz mono, each 20 s clip as two 10 s windows, embedding =
normalised mean): style centroids from the middle 20 s of every validation track that is not a prompt; a clip is
style-correct when its own style's centroid is the nearest; own-centroid cosine is kept too.
Memorisation (pre-registered E1): each clip's highest window-level cosine to the 10 s windows of the 200 LoRA training
excerpts; the threshold is the 99th percentile of the same value over all validation tracks (prompts included).
Writes olcumler/kesitler.csv, olcumler/ozet.json and olcumler/clap_gomme.npz (embedding cache)."""
import argparse
import csv
import json
import os
import sys

import librosa
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CLIPS, CONDITIONS, CUT, LORA_CSV, LORA_DATA, MEASURES, ROOT, Log, load_prompts  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split  # noqa: E402
from src.eval.audio_measures import MELODY, measure  # noqa: E402

CLAP, CLAP_RATE, WIN = "laion/larger_clap_music", 48000, 10.0
SR = 22050


def windows(path, offset=0.0, seconds=None):
    """10 s windows (48 kHz mono) covering `seconds` of the file from `offset`."""
    y, _ = librosa.load(path, sr=CLAP_RATE, mono=True, offset=offset, duration=seconds)
    step = int(WIN * CLAP_RATE)
    return [y[i:i + step] for i in range(0, len(y) - step + 1, step)]


@torch.no_grad()
def embed(model, processor, clips, device):
    inputs = processor(audio=clips, sampling_rate=CLAP_RATE, return_tensors="pt").to(device)
    out = model.get_audio_features(**inputs)
    e = getattr(out, "pooler_output", out)
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    os.makedirs(MEASURES, exist_ok=True)
    cache_path = os.path.join(MEASURES, "clap_gomme.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}
    device = "cuda"
    model = ClapModel.from_pretrained(CLAP).to(device).eval()
    processor = ClapProcessor.from_pretrained(CLAP)

    def cached(key, make):
        if key not in cache:
            cache[key] = embed(model, processor, make(), device)
        return cache[key]

    prompts = load_prompts()
    prompt_ids = {p["track_id"] for p in prompts}
    val = [r for r in load_split(args.manifest, "validation") if not r.get("exclude_reason")]
    val_windows = {}
    for r in val:
        total = librosa.get_duration(path=r["path"])
        val_windows[r["track_id"]] = cached(f"val/{r['track_id']}",
                                            lambda: windows(r["path"], max(0.0, (total - 20) / 2), 20.0))
    centroid = {}
    for style in sorted({r["style"] for r in val}):
        v = np.stack([val_windows[r["track_id"]].mean(0) for r in val
                      if r["style"] == style and r["track_id"] not in prompt_ids])
        c = v.mean(0)
        centroid[style] = c / np.linalg.norm(c)
    styles = sorted(centroid)
    cmat = np.stack([centroid[s] for s in styles])

    with open(LORA_CSV, encoding="utf-8") as f:
        train = list(csv.DictReader(f))
    train_w = np.concatenate([cached(f"lora/{r['track_id']}",
                                     lambda: windows(os.path.join(LORA_DATA, f"{r['track_id']}.flac")))
                              for r in train])
    np.savez(cache_path, **cache)
    real_nn = np.array([float((w @ train_w.T).max()) for w in val_windows.values()])
    threshold = float(np.percentile(real_nn, 99))
    log(f"olc: CLAP centroids from {sum(r['track_id'] not in prompt_ids for r in val)} non-prompt validation tracks; "
        f"memorisation threshold (99th pct of {len(real_nn)} validation tracks) = {threshold:.4f}")

    rows = []
    for cond in args.conditions:
        for item in prompts:
            path = os.path.join(CLIPS, cond, f"{item['clip']}.wav")
            if not os.path.exists(path):
                continue
            wav, _ = librosa.load(path, sr=SR, mono=True)
            values, _, _ = measure(wav, SR)
            w = cached(f"{cond}/{item['clip']}", lambda: windows(path))
            e = w.mean(0) / np.linalg.norm(w.mean(0))
            sims = cmat @ e
            row = {"condition": cond, "clip": item["clip"], "style": item["style"], "track_id": item["track_id"],
                   "listening": item["listening"], **{k: values[k] for k in MELODY},
                   "clap_style_pred": styles[int(sims.argmax())], "clap_style_correct": styles[int(sims.argmax())] == item["style"],
                   "clap_own_style_cos": float(sims[styles.index(item["style"])]),
                   "lora_train_max_cos": float((w @ train_w.T).max())}
            rows.append(row)
        log(f"olc: {cond} measured")
    np.savez(cache_path, **cache)
    with open(os.path.join(MEASURES, "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {"clips_per_condition": {}, "memorisation_threshold": threshold,
               "validation_nn_cos": {"median": float(np.median(real_nn)), "p99": threshold}}
    for cond in args.conditions:
        part = [r for r in rows if r["condition"] == cond]
        if not part:
            continue
        summary["clips_per_condition"][cond] = len(part)
        summary[cond] = {k: float(np.mean([r[k] for r in part])) for k in (*MELODY, "clap_own_style_cos")}
        summary[cond]["clap_style_accuracy"] = float(np.mean([r["clap_style_correct"] for r in part]))
        nn = np.array([r["lora_train_max_cos"] for r in part])
        summary[cond]["lora_train_max_cos_median"] = float(np.median(nn))
        summary[cond]["over_memorisation_threshold"] = int((nn > threshold).sum())
    if "ace_lora" in summary:
        summary["E1_memorisation"] = bool(summary["ace_lora"]["over_memorisation_threshold"] > 0.2 * 40)
    with open(os.path.join(MEASURES, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"olc: summary -> olcumler/ozet.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
