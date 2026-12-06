"""Shared paths, track selection and the log of asama1_seslestirici (experiments/iki_asamali_zincir/PLAN.md §4).
Standard library only."""
import csv
import hashlib
import json
import os
import random
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
EXP = os.path.join(ROOT, "experiments", "iki_asamali_zincir", "asama1_seslestirici")
V2 = os.path.join(ROOT, "experiments", "hibrit_v2_repa")
V1 = os.path.join(ROOT, "experiments", "hibrit_gizil_pilotu")
PILOT = os.path.join(ROOT, "experiments", "hazir_model_pilotu")
PREREG = os.path.join(EXP, "on_kayit_karar_kurali.md")
LOG = os.path.join(EXP, "uretim.log")
VAE_DIR = os.path.join(ROOT, "tools", "ACE-Step-1.5", "checkpoints", "vae")
VAE_RATE = 48000
LATENT_FPS = 25
MANIFEST = os.path.join(ROOT, "data", "manifests", "tracks.csv")
LATENTS = os.path.join(ROOT, "data", "cache", "ace_vae_latents")
ROLLS = os.path.join(ROOT, "data", "cache", "basic_pitch_roll_25fps_v2")  # time-correct rolls (nota_rulosu.py)
WINDOW = 750  # 30 s of latent frames
CUT = (5.0, 25.0)  # seconds kept of every generated 30 s window
CLIPS = os.path.join(EXP, "kesitler")
MEASURE_CLIPS = os.path.join(CLIPS, "olcum")  # <system>/<name>.wav
LISTEN_CLIPS = os.path.join(CLIPS, "dinleme")  # <condition>/gNN.wav
MEASURES = os.path.join(EXP, "olcumler")
LISTEN = os.path.join(EXP, "dinleme")
LISTEN_SEED = 61  # on_kayit §5: listening tracks
MEASURE_SEED = 71  # on_kayit §6: measurement tracks
PAGE_SEED = 67  # on_kayit §5: group order and letters


def prereg_sha():
    if not os.path.exists(PREREG):
        return "missing"
    with open(PREREG, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Log:
    """Appends to uretim.log (env ASAMA1_LOG overrides it for code tests)."""

    def __init__(self):
        path = os.environ.get("ASAMA1_LOG", LOG)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, text):
        print(text, flush=True)
        self.f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        self.f.flush()


def validation_rows():
    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "validation" and not r["exclude_reason"]]
    return sorted(rows, key=lambda r: r["track_id"])


def latent_frames(track_id, split="validation"):
    import numpy as np
    return len(np.load(os.path.join(LATENTS, split, f"{track_id}.npy"), mmap_mode="r"))


def window_start(track_id, split="validation"):
    """First latent frame of the middle 30 s window (as the validation windows of egit.py)."""
    return (latent_frames(track_id, split) - WINDOW) // 2


def _ids(path):
    with open(path, encoding="utf-8") as f:
        return {p["track_id"] for p in json.load(f)}


def listening_groups(styles):
    """on_kayit §5: 2 validation tracks per style, random.Random(LISTEN_SEED); first from tracks never used as a prompt
    or in a listening; a style with fewer than 2 is filled from the pretrained pilot's prompt tracks that were never in
    the hibrit v1 or v2 listening. v1/v2 listening tracks are never chosen. Group n (1-20) has seed 100 + n."""
    prompts = _ids(os.path.join(PILOT, "istemler.json")) | _ids(os.path.join(PILOT, "v2", "siralama_istemleri.json"))
    heard = _ids(os.path.join(V1, "dinleme", "gruplar.json")) | _ids(os.path.join(V2, "dinleme", "gruplar.json"))
    rows = validation_rows()
    rng, groups = random.Random(LISTEN_SEED), []
    for style in styles:
        mine = [r for r in rows if r["style"] == style]
        fresh = [r for r in mine if r["track_id"] not in prompts | heard]
        chosen = rng.sample(fresh, min(2, len(fresh)))
        if len(chosen) < 2:
            spare = [r for r in mine if r["track_id"] in prompts - heard]
            chosen += rng.sample(spare, 2 - len(chosen))
        for r in chosen:
            n = len(groups) + 1
            groups.append({"group": n, "name": f"g{n:02d}", "seed": 100 + n, "style": style,
                           "track_id": r["track_id"], "path": r["path"]})
    return groups


def measure_tracks(styles):
    """on_kayit §6: 10 validation tracks per style outside the listening groups (all of them when fewer remain:
    newage has 9), random.Random(MEASURE_SEED); clip name <style>_<k>, seed 3000 + k."""
    skip = {g["track_id"] for g in listening_groups(styles)}
    rows = validation_rows()
    rng, out = random.Random(MEASURE_SEED), []
    for style in styles:
        mine = [r for r in rows if r["style"] == style and r["track_id"] not in skip]
        for k, r in enumerate(rng.sample(mine, min(10, len(mine)))):
            out.append({"name": f"{style}_{k}", "style": style, "seed": 3000 + k, "track_id": r["track_id"],
                        "path": r["path"]})
    return out
