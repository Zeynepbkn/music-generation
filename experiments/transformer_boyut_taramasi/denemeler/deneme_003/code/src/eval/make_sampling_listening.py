"""Blind melody page comparing sampling settings by ear, from clips a sampling sweep already rendered.

Every setting folder under sampling_dir holds <style>_<track>_uretilen.wav for the same prompts. Tracks already used in
earlier listening pages are left out, tracks_per_style are drawn per style, and each drawn track appears once per
setting. The page and its three questions are the ones of pitch_change_validation.py; the answer key stays outside the
page and src/eval/review_harmonic_listening.py joins the ratings with the measures afterwards."""
import argparse
import csv
import json
import os
import random
import sys

import numpy as np
import pyloudnorm
import soundfile as sf
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.eval.audio_measures import measure  # noqa: E402
from src.eval.pitch_change_validation import METRICS, PAGE  # noqa: E402
from src.experiments import snapshot_code  # noqa: E402

SUFFIX = "_uretilen.wav"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="experiments/<name>/config.yaml")
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = os.path.dirname(args.config)
    snapshot_code(out)
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]

    folders = {c: os.path.join(cfg["sampling_dir"], s) for c, s in cfg["settings"].items()}
    stems = [set(n[:-len(SUFFIX)] for n in os.listdir(d) if n.endswith(SUFFIX)) for d in folders.values()]
    common = sorted(set.intersection(*stems))
    listened = set()
    for key in cfg["exclude_listened"]:
        with open(key, encoding="utf-8", newline="") as f:
            listened |= {r["track_id"] for r in csv.DictReader(f)}
    rng = random.Random(cfg["seed"])
    picked = []
    for style in sorted({s.split("_", 1)[0] for s in common}):
        group = [s for s in common if s.split("_", 1)[0] == style and s.split("_", 1)[1] not in listened]
        picked += sorted(rng.sample(group, cfg["tracks_per_style"]))
    print(f"{len(picked)} tracks ({len(common)} in every setting, {len(listened)} listened before): {', '.join(picked)}",
          flush=True)

    clips = [{"condition": c, "style": s.split("_", 1)[0], "track_id": s.split("_", 1)[1],
              "source_file": os.path.join(d, s + SUFFIX).replace("\\", "/")} for c, d in folders.items() for s in picked]
    rng.shuffle(clips)
    page_dir = os.path.join(out, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    os.makedirs(os.path.join(out, "olcumler"), exist_ok=True)
    meter = pyloudnorm.Meter(audio["sample_rate"])
    waves = [sf.read(c["source_file"], dtype="float32")[0] for c in clips]
    loudness = [meter.integrated_loudness(w) for w in waves]
    # one level for every clip, low enough that none needs limiting
    ceiling = min(lufs + 20 * np.log10(audio["max_peak"] / np.abs(w).max()) for w, lufs in zip(waves, loudness))
    target = min(audio["target_lufs"], float(ceiling))
    items = []
    for n, (clip, wav, lufs) in enumerate(zip(clips, waves, loudness), 1):
        clip["id"] = f"parca_{n:02d}"
        clip.update(measure(wav, audio["sample_rate"], cfg)[0])
        name = f"{clip['id']}.wav"
        sf.write(os.path.join(page_dir, "audio", name), np.clip(wav * 10 ** ((target - lufs) / 20), -1, 1),
                 audio["sample_rate"], subtype="PCM_16")
        items.append({"id": clip["id"], "file": f"audio/{name}"})
    print(f"{len(clips)} clips measured and levelled to {target:.1f} LUFS", flush=True)

    conditions = list(cfg["settings"])
    clips.sort(key=lambda c: (conditions.index(c["condition"]), c["style"], c["track_id"]))
    columns = ["id", "condition", "style", "track_id", *METRICS, "source_file"]
    with open(os.path.join(out, "olcumler", "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: c[k] for k in columns} for c in clips)
    summary = {"config": cfg, "lufs": round(target, 2), "tracks": picked,
               "per_condition": {c: {m: {"mean": float(np.mean([x[m] for x in clips if x["condition"] == c])),
                                         "std": float(np.std([x[m] for x in clips if x["condition"] == c], ddof=1))}
                                     for m in METRICS} for c in conditions}}
    with open(os.path.join(out, "olcumler", "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "dinleme", "key.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "condition", "style", "track_id", "source_file"])
        writer.writeheader()
        writer.writerows({k: c[k] for k in writer.fieldnames} for c in sorted(clips, key=lambda c: c["id"]))
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__ITEMS__", json.dumps(items)).replace("__NAME__", cfg["name"])
                .replace("Melodi Dinlemesi 2", "Melodi Dinlemesi 3")
                .replace("Bazıları gerçek müzik, bazıları modelin ürettiği;\nhangisinin hangisi olduğu gizli.",
                         "Hepsi modelin ürettiği, farklı ayarlarla; hangisinin hangi ayar olduğu gizli."))
    print(f"{len(clips)} clips -> {page_dir}/index.html")


if __name__ == "__main__":
    main()
