"""LoRA v3, step 5 (v3/on_kayit_v3.md): the final blind listening page.

20 groups = the first two ranking prompts per style (s_<style>_01, _02), never listened to; per group gercek (middle
20 s of the track), ace_sifir and v2 (v2/adaylar/) and v3 (v3/kesitler/v3/), all seed 2000 + index. Groups, order and
letters shuffled with random.Random(17); two questions (kalite, stil); 44.1 kHz mono, -20 LUFS.
Writes v3/dinleme/sayfa/ and v3/dinleme/cevap_anahtari.json. Serve with
    python src/eval/listening_server.py --page experiments/hazir_model_pilotu/v3/dinleme/sayfa --out experiments/hazir_model_pilotu/v3/dinleme/puanlar_zeynep.csv --port 8605"""
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinleme_sayfasi import PAGE, RATE, loudness_match  # noqa: E402
from ortak import (CUT, ROOT, STYLE_TEXT, V2_BEST, V2_CANDIDATES, V2_RANK_PROMPTS, V3_CLIPS, V3_LISTEN,  # noqa: E402
                   load_prompts, v3_log)

QUESTIONS = [("kalite", "Ses kalitesi"), ("stil", "Stile uygunluk")]
CONDITIONS = ("gercek", "ace_sifir", "v2", "v3")


def clip_audio(cond, item):
    if cond == "gercek":
        total = librosa.get_duration(path=item["path"])
        seconds = CUT[1] - CUT[0]
        wav, _ = librosa.load(item["path"], sr=RATE, mono=True, offset=max(0.0, (total - seconds) / 2), duration=seconds)
        return wav
    folder = {"ace_sifir": os.path.join(V2_CANDIDATES, "ace_sifir"), "v2": os.path.join(V2_CANDIDATES, V2_BEST),
              "v3": os.path.join(V3_CLIPS, "v3")}[cond]
    wav, _ = librosa.load(os.path.join(folder, f"{item['clip']}.wav"), sr=RATE, mono=True)
    return wav


def main():
    os.chdir(ROOT)
    log = v3_log()
    page = os.path.join(V3_LISTEN, "sayfa")
    os.makedirs(os.path.join(page, "audio"), exist_ok=True)
    prompts = [p for p in load_prompts(V2_RANK_PROMPTS) if p["clip"].endswith(("_01", "_02"))]
    rng = random.Random(17)
    rng.shuffle(prompts)
    letters = "WXYZ"
    items, key = [], {}
    for n, item in enumerate(prompts, start=1):
        group = f"v3grup{n:02d}"
        order = list(CONDITIONS)
        rng.shuffle(order)
        clips = []
        for letter, cond in zip(letters, order):
            wav = clip_audio(cond, item).astype(np.float32)
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
                raise SystemExit(f"{cond}/{item['clip']}: silent or non-finite")
            sf.write(os.path.join(page, "audio", f"{group}_{letter}.wav"), loudness_match(wav, RATE), RATE,
                     subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{group}_{letter}.wav"})
            key[f"{group}_{letter}"] = {"condition": cond, "clip": item["clip"], "style": item["style"]}
        items.append({"id": group, "style": STYLE_TEXT[item["style"]], "clips": clips})
    intro = ("Her grupta aynı stil için 4 kesit var (W, X, Y, Z); sıraları her grupta rastgele. "
             "Her kesiti iki soruda 1–5 puanla (melodi sorulmuyor).")
    html = (PAGE.replace("Hazır Model Dinlemesi", "Hazır Model v3 Dinlemesi")
            .replace("Her grupta aynı stil için dört kesit var (W, X, Y, Z); sıraları her grupta rastgele. "
                     "Her kesiti üç soruda 1–5 puanla.", intro)
            .replace('const KEY = "hazir-model-pilotu";', 'const KEY = "hazir-model-v3";')
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__QUESTIONS__", json.dumps(QUESTIONS, ensure_ascii=False)))
    if intro not in html or "hazir-model-v3" not in html:
        raise SystemExit("page text not replaced")
    with open(os.path.join(page, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(V3_LISTEN, "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    log(f"v3_dinleme: {len(items)} groups x {len(CONDITIONS)} clips -> v3/dinleme/sayfa")


if __name__ == "__main__":
    main()
