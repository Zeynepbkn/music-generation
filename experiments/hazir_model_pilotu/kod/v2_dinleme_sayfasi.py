"""LoRA v2, step 7 (v2/on_kayit_v2.md): the final blind listening page.

20 groups = the pilot prompts never listened to (*_03, *_04), shuffled with random.Random(13); per group gercek,
ace_sifir (the pilot's clips) and the 1-2 chosen candidates (kesitler/v2_<name>/) under random letters; two questions
(kalite, stil); 44.1 kHz mono, -20 LUFS. Writes v2/dinleme/sayfa/ and v2/dinleme/cevap_anahtari.json. Serve with
    python src/eval/listening_server.py --page experiments/hazir_model_pilotu/v2/dinleme/sayfa --out experiments/hazir_model_pilotu/v2/dinleme/puanlar_zeynep.csv --port 8604"""
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinleme_sayfasi import PAGE, RATE, loudness_match  # noqa: E402
from ortak import CLIPS, ROOT, STYLE_TEXT, V2_LISTEN, V2_MEASURES, load_prompts, v2_log  # noqa: E402

QUESTIONS = [("kalite", "Ses kalitesi"), ("stil", "Stile uygunluk")]


def main():
    os.chdir(ROOT)
    log = v2_log()
    with open(os.path.join(V2_MEASURES, "siralama.json"), encoding="utf-8") as f:
        chosen = [f"v2_{c['name']}" for c in json.load(f)["chosen"]]
    conditions = ["gercek", "ace_sifir", *chosen]
    page = os.path.join(V2_LISTEN, "sayfa")
    os.makedirs(os.path.join(page, "audio"), exist_ok=True)
    prompts = [p for p in load_prompts() if not p["listening"]]
    rng = random.Random(13)
    rng.shuffle(prompts)
    letters = "WXYZ"[:len(conditions)]
    items, key = [], {}
    for n, item in enumerate(prompts, start=1):
        group = f"v2grup{n:02d}"
        order = list(conditions)
        rng.shuffle(order)
        clips = []
        for letter, cond in zip(letters, order):
            wav, _ = librosa.load(os.path.join(CLIPS, cond, f"{item['clip']}.wav"), sr=RATE, mono=True)
            sf.write(os.path.join(page, "audio", f"{group}_{letter}.wav"), loudness_match(wav.astype(np.float32), RATE),
                     RATE, subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{group}_{letter}.wav"})
            key[f"{group}_{letter}"] = {"condition": cond, "clip": item["clip"], "style": item["style"]}
        items.append({"id": group, "style": STYLE_TEXT[item["style"]], "clips": clips})
    intro = (f"Her grupta aynı stil için {len(conditions)} kesit var ({', '.join(letters)}); sıraları her grupta "
             f"rastgele. Her kesiti iki soruda 1–5 puanla (melodi sorulmuyor).")
    html = (PAGE.replace("Hazır Model Dinlemesi", "Hazır Model v2 Dinlemesi")
            .replace("Her grupta aynı stil için dört kesit var (W, X, Y, Z); sıraları her grupta rastgele. "
                     "Her kesiti üç soruda 1–5 puanla.", intro)
            .replace('const KEY = "hazir-model-pilotu";', 'const KEY = "hazir-model-v2";')
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__QUESTIONS__", json.dumps(QUESTIONS, ensure_ascii=False)))
    if intro not in html:
        raise SystemExit("page intro not replaced")
    with open(os.path.join(page, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(V2_LISTEN, "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    log(f"v2_dinleme: {len(items)} groups x {len(conditions)} clips ({conditions}) -> v2/dinleme/sayfa")


if __name__ == "__main__":
    main()
