"""LoRA v2, step 1 (v2/on_kayit_v2.md): validation-loss data and the prompts of the automatic ranking.

Both come from the validation split and never overlap the 40 pilot prompts (istemler.json) or each other:
- validation loss: 3 tracks per style (track_id order, random.Random(31)), the middle 60 s -> v2/val_veri/<track_id>.flac
  (44.1 kHz stereo) + v2/val_veri/dataset.json (Side-Step format, same captions as the training data);
- ranking prompts: 4 tracks per style (random.Random(32)) -> v2/siralama_istemleri.json (same fields as istemler.json).
Run from the project root with the project environment:
    python experiments/hazir_model_pilotu/kod/v2_hazirla.py"""
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hazirla import TRAIN_RATE, by_style, middle  # noqa: E402
from ortak import (ROOT, STYLE_TEXT, TRAIN_SECONDS, V2_RANK_PROMPTS, V2_VAL_DATA, caption, load_prompts,  # noqa: E402
                   v2_log)

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split  # noqa: E402

VAL_PER_STYLE, RANK_PER_STYLE = 3, 4


def main():
    os.chdir(ROOT)
    log = v2_log()
    used = {p["track_id"] for p in load_prompts()}
    val = by_style(load_split("data/manifests/tracks.csv", "validation"))

    rng = random.Random(31)
    loss_tracks = []
    for style in sorted(val):
        pool = [r for r in val[style] if r["track_id"] not in used]
        loss_tracks += rng.sample(pool, VAL_PER_STYLE)
    used |= {r["track_id"] for r in loss_tracks}

    rng = random.Random(32)
    prompts, index = [], 0
    for style in sorted(val):
        pool = [r for r in val[style] if r["track_id"] not in used]
        for n, r in enumerate(rng.sample(pool, RANK_PER_STYLE), start=1):
            prompts.append({"index": index, "clip": f"s_{style}_{n:02d}", "style": style, "track_id": r["track_id"],
                            "artist": r["artist"], "path": r["path"], "caption": caption(style, r["tags"]),
                            "listening": False})
            index += 1
    with open(V2_RANK_PROMPTS, "w", encoding="utf-8") as f:
        json.dump(prompts, f, indent=2, ensure_ascii=False)

    os.makedirs(V2_VAL_DATA, exist_ok=True)
    samples = []
    for r in loss_tracks:
        name = f"{r['track_id']}.flac"
        target = os.path.join(V2_VAL_DATA, name)
        if not os.path.exists(target):
            wav, _ = middle(r["path"], TRAIN_SECONDS, rate=TRAIN_RATE, mono=False)
            wav = np.atleast_2d(wav)
            if wav.shape[0] == 1:
                wav = np.repeat(wav, 2, axis=0)
            sf.write(target, wav.T, TRAIN_RATE, subtype="PCM_16")
        samples.append({"audio_path": f"./{name}", "filename": name, "caption": caption(r["style"], r["tags"]),
                        "genre": STYLE_TEXT[r["style"]], "lyrics": "[Instrumental]", "is_instrumental": True,
                        "duration": round(sf.info(target).duration, 2), "labeled": True, "style": r["style"],
                        "track_id": r["track_id"]})
    dataset = {"metadata": {"name": "hazir_model_pilotu_v2_val", "custom_tag": "", "tag_position": "prepend",
                            "num_samples": len(samples), "all_instrumental": True, "genre_ratio": 0},
               "samples": samples}
    with open(os.path.join(V2_VAL_DATA, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    log(f"v2_hazirla: {len(samples)} validation-loss tracks ({VAL_PER_STYLE}/style, Random(31)) -> v2/val_veri; "
        f"{len(prompts)} ranking prompts ({RANK_PER_STYLE}/style, Random(32)) -> v2/siralama_istemleri.json")


if __name__ == "__main__":
    main()
