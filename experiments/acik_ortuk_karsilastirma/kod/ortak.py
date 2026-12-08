"""Shared paths and the log of acik_ortuk_karsilastirma (copied from hibrit_v2_repa/kod/ortak.py). Standard library only."""
import hashlib
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXP = os.path.join(ROOT, "experiments", "acik_ortuk_karsilastirma")
V2 = os.path.join(ROOT, "experiments", "hibrit_v2_repa")
V1 = os.path.join(ROOT, "experiments", "hibrit_gizil_pilotu")
PREREG = os.path.join(EXP, "on_kayit_karar_kurali.md")
LOG = os.path.join(EXP, "uretim.log")
VAE_DIR = os.path.join(ROOT, "tools", "ACE-Step-1.5", "checkpoints", "vae")
VAE_RATE = 48000
LATENT_FPS = 25
MANIFEST = os.path.join(ROOT, "data", "manifests", "tracks.csv")
LATENTS = os.path.join(ROOT, "data", "cache", "ace_vae_latents")
ROLLS = os.path.join(ROOT, "data", "cache", "basic_pitch_roll_25fps_v2")  # time-correct rolls


def prereg_sha():
    if not os.path.exists(PREREG):
        return "missing"
    with open(PREREG, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Log:
    """Appends to uretim.log; every new process logs the pre-registration hash once."""

    def __init__(self, name=""):
        path = os.environ.get("V2B_LOG", LOG)  # code tests log elsewhere
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        self.name = name

    def __call__(self, text):
        print(text, flush=True)
        self.f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        self.f.flush()


CUT = (5.0, 25.0)
CLIPS = os.path.join(EXP, "kesitler")
MEASURE_CLIPS = os.path.join(CLIPS, "olcum")  # §4: <system>/<style>_<seed>.wav
LISTEN_CLIPS = os.path.join(CLIPS, "dinleme")  # §5: <condition>/gNN.wav
MEASURES = os.path.join(EXP, "olcumler")
LISTEN = os.path.join(EXP, "dinleme")
MEASURE_SEEDS = range(3000, 3010)
PILOT = os.path.join(ROOT, "experiments", "hazir_model_pilotu")
SYSTEMS = ("hibrit_v2", "hibrit_v1", "sifirdan", "ace_sifir")


def measure_jobs(styles):
    """§4: 10 styles x 10 seeds -> (name, style, seed)."""
    return [(f"{s}_{seed}", s, seed) for s in styles for seed in MEASURE_SEEDS]


def listening_groups(styles):
    """§5: 2 validation tracks per style, random.Random(53); first from tracks never used as a prompt or in a
    listening, a style with fewer than 2 such tracks is filled from the pretrained pilot's prompt tracks (never from
    the hibrit v1 listening); group n (1-20) has seed 100 + n."""
    import csv
    import json
    import random

    def ids(path):
        with open(path, encoding="utf-8") as f:
            return {p["track_id"] for p in json.load(f)}

    prompts = ids(os.path.join(PILOT, "istemler.json")) | ids(os.path.join(PILOT, "v2", "siralama_istemleri.json"))
    v1_listening = ids(os.path.join(V1, "dinleme", "gruplar.json"))
    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "validation" and not r["exclude_reason"]]
    rng, groups = random.Random(53), []
    for style in styles:
        mine = sorted((r for r in rows if r["style"] == style), key=lambda r: r["track_id"])
        fresh = [r for r in mine if r["track_id"] not in prompts | v1_listening]
        chosen = rng.sample(fresh, min(2, len(fresh)))
        if len(chosen) < 2:
            spare = [r for r in mine if r["track_id"] in prompts - v1_listening]
            chosen += rng.sample(spare, 2 - len(chosen))
        for r in chosen:
            n = len(groups) + 1
            groups.append({"group": n, "name": f"g{n:02d}", "seed": 100 + n, "style": style,
                           "track_id": r["track_id"], "path": r["path"]})
    return groups


# ---------- on_kayit §3-§6: test set, listening groups, measurement jobs (added 6 Dec 2026) ----------
A1 = os.path.join(ROOT, "experiments", "iki_asamali_zincir", "asama1_seslestirici")  # sesleştirici
A2 = os.path.join(ROOT, "experiments", "iki_asamali_zincir", "asama2_besteci")  # besteci
SIFIRDAN = "experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt"  # = models/sifirdan_en_iyi_2026-11-19
WINDOW = 750  # 30 s of latent frames
CUT = (5.0, 25.0)  # seconds kept of every 30 s window (all earlier listenings)
CLIPS = os.path.join(EXP, "kesitler")
LISTEN_CLIPS = os.path.join(CLIPS, "dinleme")  # <condition>/gNN.wav
MEASURE_CLIPS = os.path.join(CLIPS, "olcum")  # <system>/<track_id>.wav
ZINCIR_ROLLS = os.path.join(EXP, "rulolar")  # dinleme/gNN.npy, olcum/<track_id>.npy (composer rolls, uint8)
LISTEN = os.path.join(EXP, "dinleme")
MEASURES = os.path.join(EXP, "olcumler")
LISTEN_SEED, PAGE_SEED = 97, 101  # on_kayit §4
GROUP_SEED0, MEASURE_SEED0 = 300, 5000  # group n -> seed 300 + n; measurement track i -> 5000 + i
GROUPS_PER_STYLE = 3
CONDITIONS = ("gercek", "seslestirici", "zincir", "v2b", "sifirdan")  # on_kayit §4, 5 clips per group


def test_rows():
    """The sealed test split (read only), sorted by track id."""
    import csv
    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test" and not r["exclude_reason"]]
    return sorted(rows, key=lambda r: r["track_id"])


def roll_file(track_id, split="test"):
    return os.path.join(ROLLS, split, f"{track_id}.npy")


def window_start(track_id, split="test"):
    """First frame of the middle 30 s window (the roll has exactly as many frames as the latent)."""
    import numpy as np
    return (len(np.load(roll_file(track_id, split), mmap_mode="r")) - WINDOW) // 2


def listening_groups(styles):
    """on_kayit §4: 3 groups per style from the test set, random.Random(97). Per group two different tracks of the
    style: 'notes' (its roll goes into the sesleştirici) and 'ref' (played as gercek), from different artists where
    possible. Group n (1-30): name gNN, seed 300 + n."""
    import random
    rows, rng, groups = test_rows(), random.Random(LISTEN_SEED), []
    for style in styles:
        mine = rng.sample([r for r in rows if r["style"] == style], k=len([r for r in rows if r["style"] == style]))
        if len(mine) < 2 * GROUPS_PER_STYLE:
            raise SystemExit(f"ortak: only {len(mine)} test tracks for {style}")
        notes, pool = mine[:GROUPS_PER_STYLE], mine[GROUPS_PER_STYLE:]
        for nt in notes:
            ref = next((r for r in pool if r["artist"] != nt["artist"]), pool[0])
            pool.remove(ref)
            n = len(groups) + 1
            groups.append({"group": n, "name": f"g{n:02d}", "seed": GROUP_SEED0 + n, "style": style,
                           "notes_track": nt["track_id"], "notes_path": nt["path"], "notes_artist": nt["artist"],
                           "ref_track": ref["track_id"], "ref_path": ref["path"], "ref_artist": ref["artist"]})
    return groups


def measure_jobs():
    """on_kayit §6: every test track, its own style, seed 5000 + its index in track-id order."""
    return [{"name": r["track_id"], "track_id": r["track_id"], "path": r["path"], "style": r["style"],
             "seed": MEASURE_SEED0 + i} for i, r in enumerate(test_rows())]
