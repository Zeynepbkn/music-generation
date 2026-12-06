"""Shared paths, track selection and log of asama2_besteci (on_kayit_karar_kurali.md). Builds on asama1's ortak.py
(imported from ../../asama1_seslestirici/kod). Standard library only. The stage-1 Log writes to the file in the
environment variable ASAMA1_LOG; it is set here to asama2_besteci/uretim.log unless already set (code tests)."""
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP2 = os.path.dirname(HERE)
A1 = os.path.normpath(os.path.join(EXP2, "..", "asama1_seslestirici"))
os.environ.setdefault("ASAMA1_LOG", os.path.join(EXP2, "uretim.log"))
sys.path.insert(0, os.path.join(A1, "kod"))
from ortak import (CUT, LATENT_FPS, LATENTS, PILOT, ROLLS, ROOT, V1, V2, VAE_DIR, VAE_RATE, WINDOW, Log,  # noqa: E402,F401
                   measure_tracks, validation_rows, window_start)

PREREG2 = os.path.join(EXP2, "on_kayit_karar_kurali.md")
A1_CONFIG = os.path.join(A1, "config.yaml")
A1_MEASURE_CLIPS = os.path.join(A1, "kesitler", "olcum")  # referans, gercek, vae_tavan, seslestirici (99)
A1_MEASURES = os.path.join(A1, "olcumler")
CLIPS2 = os.path.join(EXP2, "kesitler")
MEASURE_CLIPS2 = os.path.join(CLIPS2, "olcum")  # zincir/<style>_<k>.wav
LISTEN_CLIPS2 = os.path.join(CLIPS2, "dinleme")  # <condition>/gNN.wav
ROLLS2 = os.path.join(EXP2, "rulolar")  # olcum/<name>.npy, dinleme/gNN.npy (uint8, 750 x 88)
MEASURES2 = os.path.join(EXP2, "olcumler")
LISTEN2 = os.path.join(EXP2, "dinleme")
PIANO2 = os.path.join(EXP2, "piyano_dinleme")
LISTEN_SEED2 = 73  # on_kayit §5: listening tracks
PAGE_SEED2 = 83  # on_kayit §5: group order and letters of the main page
PIANO_SEED2 = 89  # on_kayit §5: group order and letters of the piano page


def prereg_sha():
    if not os.path.exists(PREREG2):
        return "missing"
    with open(PREREG2, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _ids(path):
    with open(path, encoding="utf-8") as f:
        return {p["track_id"] for p in json.load(f)}


def listening_groups2(styles):
    """on_kayit §5: 2 validation tracks per style, random.Random(73), never one heard in an earlier listening
    (hibrit v1, hibrit v2, asama1). First from tracks never used as a prompt either; a style with fewer than 2 is
    filled from the pretrained pilot's prompt tracks. Group n (1-20): name gNN, seed 200 + n (the earlier listenings
    used 100 + n with the same style order, so 100 + n would replay their hibrit_v2 / sifirdan clips)."""
    prompts = _ids(os.path.join(PILOT, "istemler.json")) | _ids(os.path.join(PILOT, "v2", "siralama_istemleri.json"))
    heard = (_ids(os.path.join(V1, "dinleme", "gruplar.json")) | _ids(os.path.join(V2, "dinleme", "gruplar.json"))
             | _ids(os.path.join(A1, "dinleme", "gruplar.json")))
    rows = validation_rows()
    rng, groups = random.Random(LISTEN_SEED2), []
    for style in styles:
        mine = [r for r in rows if r["style"] == style and r["track_id"] not in heard]
        fresh = [r for r in mine if r["track_id"] not in prompts]
        chosen = rng.sample(fresh, min(2, len(fresh)))
        if len(chosen) < 2:
            spare = [r for r in mine if r["track_id"] in prompts]
            if len(spare) < 2 - len(chosen):
                raise SystemExit(f"ortak2: not enough unheard validation tracks for {style}")
            chosen += rng.sample(spare, 2 - len(chosen))
        for r in chosen:
            n = len(groups) + 1
            groups.append({"group": n, "name": f"g{n:02d}", "seed": 200 + n, "style": style,
                           "track_id": r["track_id"], "path": r["path"]})
    return groups
