"""Step 1 of the pretrained-model pilot: pick the prompts and the LoRA training data, write the real clips.

Prompts: 4 validation tracks per style (track_id order, random.Random(21)), the first 2 of each style go to the blind
listening. Each prompt keeps its track's caption (ortak.caption) and gets kesitler/gercek/<clip>.wav, the middle 20 s
of the source file at its own rate.
LoRA data: train only, 20 tracks per style, at most 2 per artist within a style (track_id order, random.Random(0)).
The middle 60 s of each track -> lora_veri/<track_id>.flac (44.1 kHz stereo) and lora_veri/dataset.json (Side-Step
format, all instrumental, caption only). Run from the project root with the project environment:
    python experiments/hazir_model_pilotu/kod/hazirla.py"""
import argparse
import collections
import csv
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import (CLIPS, CUT, LORA_CSV, LORA_DATA, PROMPTS, ROOT, STYLE_TEXT, TRAIN_SECONDS, Log,  # noqa: E402
                   caption)

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split  # noqa: E402

TRAIN_RATE = 44100


def by_style(rows):
    groups = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r["track_id"]):
        if not r.get("exclude_reason"):
            groups[r["style"]].append(r)
    return groups


def middle(path, seconds, rate=None, mono=True):
    total = librosa.get_duration(path=path)
    offset = max(0.0, (total - seconds) / 2)
    wav, sr = librosa.load(path, sr=rate, mono=mono, offset=offset, duration=min(seconds, total))
    return wav, sr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--prompts-per-style", type=int, default=4)
    p.add_argument("--train-per-style", type=int, default=20)
    p.add_argument("--max-per-artist", type=int, default=2)
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()

    prompts, index = [], 0
    real_dir = os.path.join(CLIPS, "gercek")
    os.makedirs(real_dir, exist_ok=True)
    val = by_style(load_split(args.manifest, "validation"))
    rng = random.Random(21)
    for style in sorted(val):
        for n, r in enumerate(rng.sample(val[style], args.prompts_per_style), start=1):
            clip = f"{style}_{n:02d}"
            wav, sr = middle(r["path"], CUT[1] - CUT[0], mono=False)
            sf.write(os.path.join(real_dir, f"{clip}.wav"), np.atleast_2d(wav).T, sr, subtype="PCM_16")
            prompts.append({"index": index, "clip": clip, "style": style, "track_id": r["track_id"],
                            "artist": r["artist"], "path": r["path"], "caption": caption(style, r["tags"]),
                            "listening": n <= 2})
            index += 1
    with open(PROMPTS, "w", encoding="utf-8") as f:
        json.dump(prompts, f, indent=2, ensure_ascii=False)
    log(f"hazirla: {len(prompts)} prompts ({args.prompts_per_style}/style, Random(21)), real clips -> kesitler/gercek")

    train = by_style(load_split(args.manifest, "train"))
    prompt_artists = {p["artist"] for p in prompts}
    rng = random.Random(0)
    chosen = []
    for style in sorted(train):
        pool = list(train[style])
        rng.shuffle(pool)
        per_artist, picked = collections.Counter(), []
        # a style with few artists (lofi: 13) may not fill up at the cap; only then the cap grows by one, in the same order
        for cap_now in range(args.max_per_artist, args.max_per_artist + 3):
            for r in pool:
                if len(picked) == args.train_per_style:
                    break
                if r not in picked and per_artist[r["artist"]] < cap_now and r["artist"] not in prompt_artists:
                    picked.append(r)
                    per_artist[r["artist"]] += 1
            if len(picked) == args.train_per_style:
                if cap_now > args.max_per_artist:
                    log(f"hazirla: {style} filled only with <= {cap_now} tracks per artist")
                break
        if len(picked) < args.train_per_style:
            raise SystemExit(f"{style}: only {len(picked)} tracks")
        chosen += picked

    os.makedirs(LORA_DATA, exist_ok=True)
    samples, rows = [], []
    for r in chosen:
        name = f"{r['track_id']}.flac"
        target = os.path.join(LORA_DATA, name)
        if not os.path.exists(target):
            wav, _ = middle(r["path"], TRAIN_SECONDS, rate=TRAIN_RATE, mono=False)
            wav = np.atleast_2d(wav)
            if wav.shape[0] == 1:
                wav = np.repeat(wav, 2, axis=0)
            sf.write(target, wav.T, TRAIN_RATE, subtype="PCM_16")
        seconds = round(sf.info(target).duration, 2)
        cap = caption(r["style"], r["tags"])
        samples.append({"audio_path": f"./{name}", "filename": name, "caption": cap, "genre": STYLE_TEXT[r["style"]],
                        "lyrics": "[Instrumental]", "is_instrumental": True, "duration": seconds, "labeled": True})
        rows.append({"track_id": r["track_id"], "style": r["style"], "artist": r["artist"], "source": r["source"],
                     "seconds": seconds, "caption": cap, "path": r["path"]})
    dataset = {"metadata": {"name": "hazir_model_pilotu", "custom_tag": "", "tag_position": "prepend",
                            "num_samples": len(samples), "all_instrumental": True, "genre_ratio": 0},
               "samples": samples}
    with open(os.path.join(LORA_DATA, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    with open(LORA_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hours = sum(r["seconds"] for r in rows) / 3600
    log(f"hazirla: LoRA data {len(rows)} train tracks ({args.train_per_style}/style, <= {args.max_per_artist}/artist, "
        f"Random(0)), {hours:.2f} h -> lora_veri/")


if __name__ == "__main__":
    main()
