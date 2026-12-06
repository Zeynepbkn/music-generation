"""LoRA v3, step 1 (v3/on_kayit_v3.md): every train track -> Side-Step tensors, in chunks to save disk.

Per chunk of 250 tracks: the middle 60 s (44.1 kHz stereo) -> v3/veri_parca/<track_id>.flac + dataset.json, Side-Step
preprocessing into v3/tensor/, check that every file became a tensor, delete the FLACs. Resumable: tracks whose tensor
exists are skipped. Writes v3/veri.csv. Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/v3_veri.py"""
import csv
import json
import os
import shutil
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lora_egit import COMMON, run  # noqa: E402
from ortak import (ROOT, STYLE_TEXT, TRAIN_SECONDS, V3_CHUNK, V3_CSV, V3_LORA, V3_TENSORS, caption,  # noqa: E402
                   v3_log)

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split  # noqa: E402

RATE, CHUNK = 44100, 250


def main():
    os.chdir(ROOT)
    log = v3_log()
    os.makedirs(V3_TENSORS, exist_ok=True)
    os.makedirs(V3_LORA, exist_ok=True)
    side_log = os.path.join(V3_LORA, "on_isleme.log")
    tracks = sorted((r for r in load_split("data/manifests/tracks.csv", "train") if not r.get("exclude_reason")),
                    key=lambda r: r["track_id"])
    rows = []
    for r in tracks:
        total = librosa.get_duration(path=r["path"])
        rows.append({"track_id": r["track_id"], "style": r["style"], "artist": r["artist"], "source": r["source"],
                     "offset": round(max(0.0, (total - TRAIN_SECONDS) / 2), 3),
                     "seconds": round(min(TRAIN_SECONDS, total), 2), "caption": caption(r["style"], r["tags"]),
                     "path": r["path"]})
    with open(V3_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"v3_veri: {len(rows)} train tracks, {sum(r['seconds'] for r in rows) / 3600:.1f} h -> v3/veri.csv")

    todo = [r for r in rows if not os.path.exists(os.path.join(V3_TENSORS, f"{r['track_id']}.pt"))]
    log(f"v3_veri: {len(rows) - len(todo)} tensors exist, {len(todo)} to do")
    for start in range(0, len(todo), CHUNK):
        chunk = todo[start:start + CHUNK]
        shutil.rmtree(V3_CHUNK, ignore_errors=True)
        os.makedirs(V3_CHUNK)
        samples = []
        for r in chunk:
            name = f"{r['track_id']}.flac"
            wav, _ = librosa.load(r["path"], sr=RATE, mono=False, offset=r["offset"], duration=r["seconds"])
            wav = np.atleast_2d(wav)
            if wav.shape[0] == 1:
                wav = np.repeat(wav, 2, axis=0)
            sf.write(os.path.join(V3_CHUNK, name), wav.T, RATE, subtype="PCM_16")
            samples.append({"audio_path": f"./{name}", "filename": name, "caption": r["caption"],
                            "genre": STYLE_TEXT[r["style"]], "lyrics": "[Instrumental]", "is_instrumental": True,
                            "duration": round(sf.info(os.path.join(V3_CHUNK, name)).duration, 2), "labeled": True})
        with open(os.path.join(V3_CHUNK, "dataset.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {"name": "hazir_model_v3", "custom_tag": "", "tag_position": "prepend",
                                    "num_samples": len(samples), "all_instrumental": True, "genre_ratio": 0},
                       "samples": samples}, f, indent=2, ensure_ascii=False)
        label = f"v3 preprocess {start + 1}-{start + len(chunk)} of {len(todo)}"
        run([*COMMON, "--preprocess", "--audio-dir", V3_CHUNK, "--dataset-json", os.path.join(V3_CHUNK, "dataset.json"),
             "--tensor-output", V3_TENSORS, "--max-duration", "240",
             "--dataset-dir", V3_TENSORS, "--output-dir", V3_LORA], side_log, log, label)
        missing = [r["track_id"] for r in chunk if not os.path.exists(os.path.join(V3_TENSORS, f"{r['track_id']}.pt"))]
        if missing:  # Side-Step exits 0 even when files fail
            raise SystemExit(f"{len(missing)} files not preprocessed, e.g. {missing[:3]}; see {side_log}")
        shutil.rmtree(V3_CHUNK, ignore_errors=True)
    total = sum(n.endswith(".pt") for n in os.listdir(V3_TENSORS))
    if total < len(rows):
        raise SystemExit(f"only {total}/{len(rows)} tensors")
    log(f"v3_veri: done, {total} tensors in v3/tensor")


if __name__ == "__main__":
    main()
