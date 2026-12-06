"""Shared paths and the log of the hybrid pilot (experiments/hibrit_gizil_pilotu). Standard library only."""
import hashlib
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXP = os.path.join(ROOT, "experiments", "hibrit_gizil_pilotu")
PREREG = os.path.join(EXP, "on_kayit_karar_kurali.md")
LOG = os.path.join(EXP, "uretim.log")
VAE_DIR = os.path.join(ROOT, "tools", "ACE-Step-1.5", "checkpoints", "vae")
PILOT = os.path.join(ROOT, "experiments", "hazir_model_pilotu")
PILOT_PROMPTS = os.path.join(PILOT, "istemler.json")
RANK_PROMPTS = os.path.join(PILOT, "v2", "siralama_istemleri.json")
VAE_RATE = 48000


def prereg_sha():
    with open(PREREG, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Log:
    """Appends to uretim.log; the first line of a new log is the pre-registration hash."""

    def __init__(self):
        path = os.environ.get("HIBRIT_LOG", LOG)  # code tests log elsewhere, never into uretim.log
        new = not os.path.exists(path)
        self.f = open(path, "a", encoding="utf-8")
        if new:
            self(f"preregistration {os.path.relpath(PREREG, ROOT)} sha256={prereg_sha()}")

    def __call__(self, text):
        print(text, flush=True)
        self.f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        self.f.flush()


# Steps 5-6 (§5 safety check, §6 final listening)
MANIFEST = os.path.join(ROOT, "data", "manifests", "tracks.csv")
CLIPS = os.path.join(EXP, "kesitler")
CHECK_CLIPS = os.path.join(CLIPS, "kontrol", "hibrit")  # §5: 40 clips on the ranking-prompt styles
LISTEN_CLIPS = os.path.join(CLIPS, "dinleme")  # §6: <condition>/gNN.wav
MEASURES = os.path.join(EXP, "olcumler")
LISTEN = os.path.join(EXP, "dinleme")
CHECK_SEED_BASE = 2000  # §5: seed 2000 + ranking-prompt index
CUT = (5.0, 25.0)


def listening_groups(styles):
    """§6: 2 never-listened validation tracks per style, random.Random(43); group n (1-20) has generator seed n."""
    import csv
    import json
    import random
    used = set()
    for path in (PILOT_PROMPTS, RANK_PROMPTS):
        with open(path, encoding="utf-8") as f:
            used |= {p["track_id"] for p in json.load(f)}
    with open(MANIFEST, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "validation" and not r.get("exclude_reason")]
    rng, groups = random.Random(43), []
    for style in styles:
        pool = sorted((r for r in rows if r["style"] == style and r["track_id"] not in used), key=lambda r: r["track_id"])
        for r in rng.sample(pool, 2):
            n = len(groups) + 1
            groups.append({"group": n, "name": f"g{n:02d}", "seed": n, "style": style, "track_id": r["track_id"],
                           "path": r["path"]})
    return groups
