"""Ear check of the short level-0 renderers, as pre-registered in
experiments/sifirdan_adim1b_kisa_renderer_denemeleri/on_kayit_karar_kurali.md.

Make (default): 2 validation tracks per style (random.Random(4)), not heard in the earlier listening tests. The middle
20 s, in four versions through Vocos: gercek (real mel), T4 (baseline VQ-VAE, renderer sees all levels), T0 (baseline,
level 0 only), A0 (candidate VQ-VAE, level 0 only). Writes kulak_kontrolu/uretim.log, kesitler/, dinleme/sayfa, the key.

--analyse: dinleme/puanlar.csv + the key -> dinleme/sonuc.json with the pre-registered decision.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.eval.coarse_level_test import PAGE  # noqa: E402
from src.eval.fine_filler_comparison import pick_tracks  # noqa: E402
from src.eval.vocoder_comparison import loudness_match  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.train.train_fine_filler import pick_sample_tracks  # noqa: E402

STEP = "experiments/sifirdan_adim1b_kisa_renderer_denemeleri"
EXP = f"{STEP}/kulak_kontrolu"
EARLIER_CSV = ("experiments/kaba_seviye_testi_transformer_style10/olcumler/kesitler.csv",
               "experiments/asama2_nedensel_ince_seviye_modeli/olcumler/kesitler.csv",
               "experiments/seviye_merdiveni_testi_transformer_style10/olcumler/kesitler.csv")
EARLIER_KEY = "experiments/sifirdan_adim1_kisa_vqvae_denemeleri/kulak_kontrolu/dinleme/cevap_anahtari.json"
# version -> (renderer experiment, token folder, levels given)
SYSTEMS = {"T4": ("renderer_kisa_taban_4seviye", "vqvae_kisa_taban_veri2635", 4),
           "T0": ("renderer_kisa_taban_0seviye", "vqvae_kisa_taban_veri2635", 1),
           "A0": ("renderer_kisa_aday_0seviye", "vqvae_kisa_seviye_birakma_kroma", 1)}
VERSIONS = ("gercek", "T4", "T0", "A0")
SR = 22050


def make(args):
    os.makedirs(args.out_dir, exist_ok=True)
    log = open(os.path.join(args.out_dir, "uretim.log"), "w", encoding="utf-8")

    def say(text):
        print(text, flush=True)
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        log.flush()

    with open(f"{STEP}/on_kayit_karar_kurali.md", "rb") as f:
        say(f"preregistration sha256={hashlib.sha256(f.read()).hexdigest()}")
    device = torch.device("cuda")
    vocos = VocosVocoder(device=device)
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    tokens_n = int(args.seconds * audio["sample_rate"] / audio["hop_length"]) // 4

    exclude = set()
    for path in EARLIER_CSV:
        with open(path, encoding="utf-8") as f:
            exclude |= {r["track_id"] for r in csv.DictReader(f)}
    with open(EARLIER_KEY, encoding="utf-8") as f:
        exclude |= {v["track_id"] for v in json.load(f).values()}
    with open("configs/fine_causal.yaml", encoding="utf-8") as f:
        fine = yaml.safe_load(f)
    manifest = fine["data"]["manifest"]
    exclude |= {r["track_id"] for r in pick_sample_tracks(load_split(manifest, "validation"), fine["train"]["sample_styles"],
                                                          fine["seed"])}
    picked = pick_tracks(manifest, 2, args.seed, exclude)
    say(f"tracks={len(picked)} excluded={len(exclude)} token_frames={tokens_n}")

    audio_dir = os.path.join(args.out_dir, "kesitler")
    os.makedirs(audio_dir, exist_ok=True)
    rows, count, starts = [], collections.Counter(), {}
    for r in picked:
        count[r["style"]] += 1
        row = {"clip": f"{r['style']}_{count[r['style']]:02d}", "track_id": r["track_id"], "style": r["style"]}
        mel = np.load(os.path.join(audio["mel_dir"], f"{r['track_id']}.npy"), mmap_mode="r")
        starts[row["clip"]] = max(0, (mel.shape[1] // 4 - tokens_n) // 2)
        first = starts[row["clip"]] * 4
        sf.write(os.path.join(audio_dir, f"{row['clip']}_gercek.wav"),
                 vocos(np.array(mel[:, first:first + tokens_n * 4], dtype=np.float32)), SR, subtype="PCM_16")
        rows.append(row)
    for version, (run, token_dir, levels) in SYSTEMS.items():
        renderer = TokenRenderer(f"experiments/{run}/checkpoints/best.pt", device)
        for row in rows:
            tokens = np.load(os.path.join("data/cache/tokens", token_dir, f"{row['track_id']}.npy"))
            start = starts[row["clip"]]
            chunk = torch.from_numpy(tokens[:levels, start:start + tokens_n].astype(np.int64)).to(device)
            sf.write(os.path.join(audio_dir, f"{row['clip']}_{version}.wav"), vocos(renderer.render(chunk, "renderer", seed=0)),
                     SR, subtype="PCM_16")
        say(f"rendered {version} with {run} (levels given: {levels})")
        del renderer

    page_dir = os.path.join(args.out_dir, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    items, key = [], {}
    for n, row in enumerate(rows, start=1):
        item = f"grup{n:02d}"
        order = list(VERSIONS)
        rng.shuffle(order)
        clips = []
        for letter, v in zip("WXYZ", order):
            wav, _ = sf.read(os.path.join(audio_dir, f"{row['clip']}_{v}.wav"), dtype="float32")
            sf.write(os.path.join(page_dir, "audio", f"{item}_{letter}.wav"), loudness_match(wav, SR), SR, subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{item}_{letter}.wav"})
            key[f"{item}_{letter}"] = {"version": v, **row}
        items.append({"id": item, "style": row["style"], "clips": clips})
    html = PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)).replace('"coarse-level-test"', '"renderer-kulak-kontrolu"')
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(args.out_dir, "dinleme", "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    say(f"listening groups={len(items)} -> {page_dir}")


def analyse(args):
    folder = os.path.join(args.out_dir, "dinleme")
    with open(os.path.join(folder, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(os.path.join(folder, "puanlar.csv"), encoding="utf-8-sig") as f:
        ratings = {r["id"]: int(r["melodi"]) for r in csv.DictReader(f) if r["melodi"]}
    groups = collections.defaultdict(dict)
    for clip, info in key.items():
        if clip in ratings:
            groups[info["clip"]][info["version"]] = ratings[clip]
    complete = {g: v for g, v in groups.items() if len(v) == len(VERSIONS)}
    score = {v: np.array([complete[g][v] for g in complete]) for v in VERSIONS}

    def compare(a, b):
        d = score[a] - score[b]
        p = float(wilcoxon(score[a], score[b]).pvalue) if np.any(d) else 1.0
        return {"mean_diff": float(d.mean()), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
                "lower": int((d < 0).sum()), "p": p, "significant": bool(abs(d.mean()) >= 0.5 and p < 0.05)}

    valid, main_result = compare("T4", "T0"), compare("A0", "T0")
    if not (valid["significant"] and valid["mean_diff"] > 0):
        decision = "kararsiz: T4 - T0 anlamli degil, kurulum bilgi miktarini ayirt edemiyor"
    elif main_result["significant"] and main_result["mean_diff"] > 0:
        decision = "0. seviyedeki melodi bilgisi duyuluyor: plan secilen ayarla Adim 2'den devam eder"
    else:
        decision = "tek seviyede melodi toplama fikri bu tasarimla kapanir: tam egitim baslatilmaz"
    result = {"groups": len(complete), "mean": {v: float(s.mean()) for v, s in score.items()}, "validity_T4_vs_T0": valid,
              "A0_vs_T0": main_result, "A0_vs_T4": compare("A0", "T4"), "decision": decision}
    with open(os.path.join(folder, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--out-dir", default=EXP)
    p.add_argument("--analyse", action="store_true")
    args = p.parse_args()
    analyse(args) if args.analyse else make(args)


if __name__ == "__main__":
    main()
