"""asama2_besteci §5: the two blind listening pages (the page code of hazir_model_pilotu, as asama1).

ana    (first): 20 groups x 4 clips gercek, zincir, hibrit_v2, sifirdan; letters W X Y Z and group order shuffled with
       random.Random(PAGE_SEED2 = 83); questions melodi, kalite, stil -> dinleme/sayfa, dinleme/cevap_anahtari.json
piyano (after the main listening): 20 groups x 2 plain-tone sonifications gercek_piyano, besteci_piyano; letters A B,
       random.Random(PIANO_SEED2 = 89); question melodi only -> piyano_dinleme/sayfa, piyano_dinleme/cevap_anahtari.json
44.1 kHz mono, -20 LUFS. Project environment:
    python experiments/iki_asamali_zincir/asama2_besteci/kod/dinleme_sayfasi.py
Serve with
    python src/eval/listening_server.py --page experiments/iki_asamali_zincir/asama2_besteci/dinleme/sayfa --out experiments/iki_asamali_zincir/asama2_besteci/dinleme/puanlar_zeynep.csv --port 8609
    python src/eval/listening_server.py --page experiments/iki_asamali_zincir/asama2_besteci/piyano_dinleme/sayfa --out experiments/iki_asamali_zincir/asama2_besteci/piyano_dinleme/puanlar_zeynep.csv --port 8610"""
import argparse
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak2 import EXP2, LISTEN2, LISTEN_CLIPS2, PAGE_SEED2, PIANO2, PIANO_SEED2, PILOT, ROOT, Log, listening_groups2  # noqa: E402

PAGES = {
    "ana": {"conditions": ("gercek", "zincir", "hibrit_v2", "sifirdan"), "letters": "WXYZ", "seed": PAGE_SEED2,
            "out": LISTEN2, "prefix": "a2grup", "title": "Zincir Dinlemesi", "key": "asama2-zincir", "melody_only": False},
    "piyano": {"conditions": ("gercek_piyano", "besteci_piyano"), "letters": "AB", "seed": PIANO_SEED2,
               "out": PIANO2, "prefix": "a2piyano", "title": "Nota Dinlemesi (sade ton)", "key": "asama2-piyano",
               "melody_only": True},
}


def build(name, spec, groups, clip_root, out_root, tools, log):
    PAGE, QUESTIONS, RATE, loudness_match, STYLE_TEXT = tools
    questions = [q for q in QUESTIONS if q[0] == "melodi"] if spec["melody_only"] else QUESTIONS
    missing = [os.path.join(clip_root, c, f"{g['name']}.wav") for g in groups for c in spec["conditions"]
               if not os.path.exists(os.path.join(clip_root, c, f"{g['name']}.wav"))]
    if missing:
        raise SystemExit(f"dinleme_sayfasi: {len(missing)} clips missing, e.g. {missing[0]}")
    page = os.path.join(out_root, "sayfa")
    os.makedirs(os.path.join(page, "audio"), exist_ok=True)
    rng = random.Random(spec["seed"])
    groups = list(groups)
    rng.shuffle(groups)
    items, key = [], {}
    for n, g in enumerate(groups, start=1):
        group = f"{spec['prefix']}{n:02d}"
        order = list(spec["conditions"])
        rng.shuffle(order)
        clips = []
        for letter, cond in zip(spec["letters"], order):
            wav, _ = librosa.load(os.path.join(clip_root, cond, f"{g['name']}.wav"), sr=RATE, mono=True)
            wav = wav.astype(np.float32)
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
                raise SystemExit(f"dinleme_sayfasi: {cond}/{g['name']} silent or non-finite")
            sf.write(os.path.join(page, "audio", f"{group}_{letter}.wav"), loudness_match(wav, RATE), RATE,
                     subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{group}_{letter}.wav"})
            key[f"{group}_{letter}"] = {"condition": cond, "group": g["name"], "track_id": g["track_id"],
                                        "style": g["style"], "seed": g["seed"]}
        items.append({"id": group, "style": STYLE_TEXT[g["style"]], "clips": clips})
    html = (PAGE.replace("Hazır Model Dinlemesi", spec["title"])
            .replace('const KEY = "hazir-model-pilotu";', f'const KEY = "{spec["key"]}";')
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__QUESTIONS__", json.dumps(questions, ensure_ascii=False)))
    if spec["title"] not in html or spec["key"] not in html:
        raise SystemExit("dinleme_sayfasi: page text not replaced")
    with open(os.path.join(page, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(out_root, "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    log(f"dinleme_sayfasi: {name}: {len(items)} groups x {len(spec['conditions'])} clips -> {os.path.relpath(page, EXP2)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=LISTEN_CLIPS2, help="code test only: another clip folder")
    p.add_argument("--cikti", help="code test only: write both pages under this folder")
    p.add_argument("--limit", type=int, help="code test only: first N groups")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    ours = sys.modules.pop("ortak")  # the pretrained pilot's page code, against its own ortak
    sys.path.insert(0, os.path.join(PILOT, "kod"))
    from dinleme_sayfasi import PAGE, QUESTIONS, RATE, loudness_match  # noqa: E402
    from ortak import STYLE_TEXT  # noqa: E402
    sys.modules["ortak"] = ours
    with open(os.path.join(EXP2, "config.yaml"), encoding="utf-8") as f:
        groups = listening_groups2(yaml.safe_load(f)["styles"])[:args.limit]
    for name, spec in PAGES.items():
        out_root = os.path.join(args.cikti, name) if args.cikti else spec["out"]
        build(name, spec, groups, args.kesitler, out_root, (PAGE, QUESTIONS, RATE, loudness_match, STYLE_TEXT), log)


if __name__ == "__main__":
    main()
