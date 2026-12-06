"""hibrit_v2_repa §5: the blind listening page.

20 groups (ortak.listening_groups); per group 4 clips: gercek (middle 20 s of the track), sifirdan, hibrit_v1,
hibrit_v2 (kesitler/dinleme/<condition>/gNN.wav). Group order and letters W X Y Z shuffled with random.Random(59);
three questions (melodi, kalite, stil) as before; 44.1 kHz mono, -20 LUFS. Writes dinleme/sayfa/ and
dinleme/cevap_anahtari.json. Project environment:
    python experiments/hibrit_v2_repa/kod/dinleme_sayfasi.py
Serve with
    python src/eval/listening_server.py --page experiments/hibrit_v2_repa/dinleme/sayfa --out experiments/hibrit_v2_repa/dinleme/puanlar_zeynep.csv --port 8607"""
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
from ortak import CUT, EXP, LISTEN, LISTEN_CLIPS, MEASURES, PILOT, ROOT, Log, listening_groups  # noqa: E402

CONDITIONS = ("gercek", "sifirdan", "hibrit_v1", "hibrit_v2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=LISTEN_CLIPS, help="code test only: another clip folder")
    p.add_argument("--cikti", default=LISTEN, help="code test only: another output folder")
    p.add_argument("--limit", type=int, help="code test only: first N groups")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    if args.kesitler == LISTEN_CLIPS:
        with open(os.path.join(MEASURES, "kontrol.json"), encoding="utf-8") as f:
            check = json.load(f)
        if not check["listening"]:
            raise SystemExit(f"dinleme_sayfasi: §4 decision is '{check['decision']}', no listening")
    ours = sys.modules.pop("ortak")  # the pretrained pilot's page, against its own ortak
    sys.path.insert(0, os.path.join(PILOT, "kod"))
    from dinleme_sayfasi import PAGE, QUESTIONS, RATE, loudness_match  # noqa: E402
    from ortak import STYLE_TEXT  # noqa: E402
    sys.modules["ortak"] = ours

    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        groups = listening_groups(yaml.safe_load(f)["styles"])[:args.limit]
    missing = [os.path.join(args.kesitler, c, f"{g['name']}.wav") for g in groups for c in CONDITIONS[1:]
               if not os.path.exists(os.path.join(args.kesitler, c, f"{g['name']}.wav"))]
    if missing:
        raise SystemExit(f"dinleme_sayfasi: {len(missing)} clips missing, e.g. {missing[0]}")
    page = os.path.join(args.cikti, "sayfa")
    os.makedirs(os.path.join(page, "audio"), exist_ok=True)
    rng = random.Random(59)
    rng.shuffle(groups)
    items, key = [], {}
    for n, g in enumerate(groups, start=1):
        group = f"v2grup{n:02d}"
        order = list(CONDITIONS)
        rng.shuffle(order)
        clips = []
        for letter, cond in zip("WXYZ", order):
            if cond == "gercek":
                seconds = CUT[1] - CUT[0]
                total = librosa.get_duration(path=g["path"])
                wav, _ = librosa.load(g["path"], sr=RATE, mono=True, offset=max(0.0, (total - seconds) / 2),
                                      duration=seconds)
            else:
                wav, _ = librosa.load(os.path.join(args.kesitler, cond, f"{g['name']}.wav"), sr=RATE, mono=True)
            wav = wav.astype(np.float32)
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
                raise SystemExit(f"dinleme_sayfasi: {cond}/{g['name']} silent or non-finite")
            sf.write(os.path.join(page, "audio", f"{group}_{letter}.wav"), loudness_match(wav, RATE), RATE,
                     subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{group}_{letter}.wav"})
            key[f"{group}_{letter}"] = {"condition": cond, "group": g["name"], "track_id": g["track_id"],
                                        "style": g["style"], "seed": g["seed"]}
        items.append({"id": group, "style": STYLE_TEXT[g["style"]], "clips": clips})
    html = (PAGE.replace("Hazır Model Dinlemesi", "Hibrit v2 Dinlemesi")
            .replace('const KEY = "hazir-model-pilotu";', 'const KEY = "hibrit-v2-repa";')
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__QUESTIONS__", json.dumps(QUESTIONS, ensure_ascii=False)))
    if "Hibrit v2 Dinlemesi" not in html or "hibrit-v2-repa" not in html:
        raise SystemExit("dinleme_sayfasi: page text not replaced")
    with open(os.path.join(page, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(args.cikti, "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    log(f"dinleme_sayfasi: {len(items)} groups x {len(CONDITIONS)} clips -> {os.path.relpath(page, EXP)}")


if __name__ == "__main__":
    main()
