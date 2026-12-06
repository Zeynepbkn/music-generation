"""Diagnostic test after the "Bozulma" decision (exploratory, NOT part of the pre-registered decision).

Question: is the damage from too much training (then the epoch-20 checkpoint or a weaker adapter should sound fine) or
from the training mode itself (then every variant is damaged)? 10 groups = the first prompt of each style; per group
four clips in random letters: ace_sifir, ace_lora (final, scale 1), tani_ep20 (epoch 20, scale 1), tani_yarim (final,
scale 0.5). Two questions (kalite, stil). Same loudness/rate handling as the main page. Writes dinleme/tani/sayfa/ and
dinleme/tani/cevap_anahtari.json. Serve with
    python src/eval/listening_server.py --page experiments/hazir_model_pilotu/dinleme/tani/sayfa --out experiments/hazir_model_pilotu/dinleme/tani/puanlar_zeynep.csv"""
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinleme_sayfasi import PAGE, RATE, loudness_match  # noqa: E402
from ortak import CLIPS, LISTEN, ROOT, STYLE_TEXT, Log, load_prompts  # noqa: E402

VARIANTS = ["ace_sifir", "ace_lora", "tani_ep20", "tani_yarim"]
QUESTIONS = [("kalite", "Ses kalitesi"), ("stil", "Stile uygunluk")]
OUT = os.path.join(LISTEN, "tani")


def main():
    os.chdir(ROOT)
    log = Log()
    page = os.path.join(OUT, "sayfa")
    os.makedirs(os.path.join(page, "audio"), exist_ok=True)
    prompts = [p for p in load_prompts() if p["clip"].endswith("_01")]
    rng = random.Random(11)
    rng.shuffle(prompts)
    items, key = [], {}
    for n, item in enumerate(prompts, start=1):
        group = f"tani{n:02d}"
        order = list(VARIANTS)
        rng.shuffle(order)
        clips = []
        for letter, cond in zip("WXYZ", order):
            wav, _ = librosa.load(os.path.join(CLIPS, cond, f"{item['clip']}.wav"), sr=RATE, mono=True)
            sf.write(os.path.join(page, "audio", f"{group}_{letter}.wav"), loudness_match(wav.astype(np.float32), RATE),
                     RATE, subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{group}_{letter}.wav"})
            key[f"{group}_{letter}"] = {"condition": cond, "clip": item["clip"], "style": item["style"]}
        items.append({"id": group, "style": STYLE_TEXT[item["style"]], "clips": clips})
    html = (PAGE.replace("Hazır Model Dinlemesi", "Hazır Model Tanı Testi")
            .replace("Her kesiti üç soruda 1–5 puanla.", "Her kesiti iki soruda 1–5 puanla (melodi sorulmuyor).")
            .replace('const KEY = "hazir-model-pilotu";', 'const KEY = "hazir-model-tani";')
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__QUESTIONS__", json.dumps(QUESTIONS, ensure_ascii=False)))
    with open(os.path.join(page, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(OUT, "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    log(f"tani: {len(items)} groups x {len(VARIANTS)} clips -> dinleme/tani/sayfa (exploratory, not the decision)")


if __name__ == "__main__":
    main()
