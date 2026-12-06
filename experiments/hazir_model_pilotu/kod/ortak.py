"""Shared paths and helpers of the pretrained-model pilot (experiments/hazir_model_pilotu).

Imports only the standard library, so both the project environment and tools/acestep_env can load it."""
import hashlib
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXP = os.path.join(ROOT, "experiments", "hazir_model_pilotu")
PREREG = os.path.join(EXP, "on_kayit_karar_kurali.md")
PROMPTS = os.path.join(EXP, "istemler.json")
LORA_CSV = os.path.join(EXP, "lora_veri.csv")
LORA_DATA = os.path.join(EXP, "lora_veri")
LORA_TENSORS = os.path.join(EXP, "lora_tensor")
LORA_OUT = os.path.join(EXP, "lora")
CLIPS = os.path.join(EXP, "kesitler")
MEASURES = os.path.join(EXP, "olcumler")
LISTEN = os.path.join(EXP, "dinleme")
ACE_DIR = os.path.join(ROOT, "tools", "ACE-Step-1.5")

# LoRA v2 (v2/on_kayit_v2.md)
V2 = os.path.join(EXP, "v2")
V2_PREREG = os.path.join(V2, "on_kayit_v2.md")
V2_LOG = os.path.join(V2, "uretim_v2.log")
V2_VAL_DATA = os.path.join(V2, "val_veri")  # validation-loss excerpts (30 validation tracks)
V2_VAL_TENSORS = os.path.join(V2, "val_tensor")
V2_RANK_PROMPTS = os.path.join(V2, "siralama_istemleri.json")  # 40 validation prompts for the automatic ranking
V2_LORA = os.path.join(V2, "lora")
V2_CANDIDATES = os.path.join(V2, "adaylar")  # generated clips per candidate
V2_ADAPTERS = os.path.join(V2, "aday_adaptorler")  # dot-free copies of the chosen checkpoints
V2_MEASURES = os.path.join(V2, "olcumler")
V2_LISTEN = os.path.join(V2, "dinleme")
V2_SCALES = (0.25, 0.5, 0.75, 1.0)
V2_SEED_BASE = 2000

# LoRA v3, full train data (v3/on_kayit_v3.md)
V3 = os.path.join(EXP, "v3")
V3_PREREG = os.path.join(V3, "on_kayit_v3.md")
V3_LOG = os.path.join(V3, "uretim_v3.log")
V3_CSV = os.path.join(V3, "veri.csv")  # every train track used, with its caption
V3_CHUNK = os.path.join(V3, "veri_parca")  # temporary FLAC chunk, deleted after preprocessing
V3_TENSORS = os.path.join(V3, "tensor")
V3_LORA = os.path.join(V3, "lora")
V3_ADAPTER = os.path.join(V3, "adaptor")  # dot-free copy of the best checkpoint
V3_CLIPS = os.path.join(V3, "kesitler")
V3_MEASURES = os.path.join(V3, "olcumler")
V3_LISTEN = os.path.join(V3, "dinleme")
V3_SCALE = 0.5
V2_BEST = "ep100_g050"  # the v2 candidate with the best listening means

CONDITIONS = ("gercek", "sifirdan", "ace_sifir", "ace_lora")
GEN_SECONDS = 30.0  # every system generates this long
CUT = (5.0, 25.0)  # the 20 s window used for measures and listening
TRAIN_SECONDS = 60.0  # LoRA training excerpt, from the middle of the track
SEED_BASE = 1000  # ACE seed = SEED_BASE + prompt index, same for ace_sifir and ace_lora

# genre:<style> as the caption says it; the style names of the manifest are folded words
STYLE_TEXT = {"ambient": "ambient", "chillout": "chillout", "classical": "classical", "easylistening": "easy listening",
              "electronic": "electronic", "jazz": "jazz", "lofi": "lofi hip hop", "newage": "new age",
              "other": "instrumental", "soundtrack": "soundtrack"}
WORD = {"easylistening": "easy listening", "newage": "new age", "electricguitar": "electric guitar",
        "electricpiano": "electric piano", "acousticguitar": "acoustic guitar", "classicalguitar": "classical guitar",
        "triphop": "trip hop", "hiphop": "hip hop", "instrumentalpop": "instrumental pop", "drumnbass": "drum and bass",
        "ambiental": "ambient", "doublebass": "double bass", "acousticbassguitar": "acoustic bass guitar"}


def caption(style, tags, max_each=3):
    """'<style>, instrumental, <up to 3 other genres>, <up to 3 instruments>, <up to 3 moods>' from the manifest tags."""
    groups = {"genre": [], "instrument": [], "mood": []}
    for tag in (tags or "").split("|"):
        kind, _, value = tag.partition(":")
        if kind in groups and value and value != style:
            text = WORD.get(value, value)
            if text not in groups[kind] and text != STYLE_TEXT[style]:
                groups[kind].append(text)
    parts = [STYLE_TEXT[style], "instrumental"]
    for kind in ("genre", "instrument", "mood"):
        parts += groups[kind][:max_each]
    return ", ".join(dict.fromkeys(parts))


def prereg_sha(path=PREREG):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Log:
    """Appends to uretim.log; the first line of a new log is the pre-registration hash."""

    def __init__(self, path=os.path.join(EXP, "uretim.log"), prereg=PREREG):
        new = not os.path.exists(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        if new:
            self(f"preregistration {os.path.relpath(prereg, ROOT)} sha256={prereg_sha(prereg)}")

    def __call__(self, text):
        print(text, flush=True)
        self.f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        self.f.flush()


def load_prompts(path=PROMPTS):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def v2_log():
    return Log(V2_LOG, V2_PREREG)


def v3_log():
    return Log(V3_LOG, V3_PREREG)
