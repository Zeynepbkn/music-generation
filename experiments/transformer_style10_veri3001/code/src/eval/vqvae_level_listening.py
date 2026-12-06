"""Ear check of the short VQ-VAE runs, as pre-registered in
experiments/sifirdan_adim1_kisa_vqvae_denemeleri/kulak_kontrolu/on_kayit_karar_kurali.md.

Make (default): 1 validation track per style (random.Random(3)), not heard in the earlier listening tests. The middle
20 s of mel, in four versions through Vocos (no renderer): gercek, taban_tum (baseline, all levels), taban_0
(baseline, level 0 only), aday_0 (candidate, level 0 only). Writes uretim.log, kesitler/, dinleme/sayfa and the key.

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
from src.generate.render import VocosVocoder  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402
from src.train.train_fine_filler import pick_sample_tracks  # noqa: E402

EXP = "experiments/sifirdan_adim1_kisa_vqvae_denemeleri/kulak_kontrolu"
EARLIER_TESTS = ("experiments/kaba_seviye_testi_transformer_style10/olcumler/kesitler.csv",
                 "experiments/asama2_nedensel_ince_seviye_modeli/olcumler/kesitler.csv",
                 "experiments/seviye_merdiveni_testi_transformer_style10/olcumler/kesitler.csv")
BASELINE = "experiments/vqvae_kisa_taban_veri2635/checkpoints/best.pt"
CANDIDATE = "experiments/vqvae_kisa_seviye_birakma_kroma/checkpoints/best.pt"
VERSIONS = ("gercek", "taban_tum", "taban_0", "aday_0")
SR = 22050


def load(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = VQVAE(state["config"]["model"]).to(device).eval()
    model.load_state_dict(state["model"])
    return model, state["config"]


def make(args):
    os.makedirs(args.out_dir, exist_ok=True)
    log = open(os.path.join(args.out_dir, "uretim.log"), "w", encoding="utf-8")

    def say(text):
        print(text, flush=True)
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        log.flush()

    with open(f"{EXP}/on_kayit_karar_kurali.md", "rb") as f:
        say(f"preregistration sha256={hashlib.sha256(f.read()).hexdigest()}")
    device = torch.device("cuda")
    base, cfg = load(BASELINE, device)
    cand, _ = load(CANDIDATE, device)
    vocos = VocosVocoder(device=device)
    stats = np.load(cfg["data"]["stats_path"])
    mean, std = float(stats["mean"]), float(stats["std"])
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    frames = int(args.seconds * audio["sample_rate"] / audio["hop_length"]) // 4 * 4

    exclude = set()
    for path in EARLIER_TESTS:
        with open(path, encoding="utf-8") as f:
            exclude |= {r["track_id"] for r in csv.DictReader(f)}
    with open("configs/fine_causal.yaml", encoding="utf-8") as f:
        fine = yaml.safe_load(f)
    val_rows = load_split(cfg["data"]["manifest"], "validation")
    exclude |= {r["track_id"] for r in pick_sample_tracks(val_rows, fine["train"]["sample_styles"], fine["seed"])}
    picked = pick_tracks(cfg["data"]["manifest"], 1, args.seed, exclude)
    say(f"tracks={len(picked)} excluded={len(exclude)} frames={frames} baseline={BASELINE} candidate={CANDIDATE}")

    audio_dir = os.path.join(args.out_dir, "kesitler")
    os.makedirs(audio_dir, exist_ok=True)
    rows = []
    for r in picked:
        mel = np.load(os.path.join(cfg["data"]["mel_dir"], f"{r['track_id']}.npy"), mmap_mode="r")
        start = max(0, (mel.shape[1] - frames) // 2)
        real = np.array(mel[:, start:start + frames], dtype=np.float32)
        x = torch.from_numpy((real - mean) / std)[None].to(device)

        def decode(model, k):
            with torch.no_grad():
                return model(x, torch.full((1,), k, device=device))[0][0].float().cpu().numpy() * std + mean

        mels = {"gercek": real, "taban_tum": decode(base, 4), "taban_0": decode(base, 1), "aday_0": decode(cand, 1)}
        for v in VERSIONS:
            sf.write(os.path.join(audio_dir, f"{r['style']}_{v}.wav"), vocos(mels[v]), SR, subtype="PCM_16")
        rows.append({"clip": r["style"], "track_id": r["track_id"], "style": r["style"]})
        say(f"rendered {r['style']} {r['track_id']}")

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
    html = PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)).replace('"coarse-level-test"', '"vqvae-kulak-kontrolu"')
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
        return {"mean_diff": float(d.mean()), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
                "lower": int((d < 0).sum()), "p": float(wilcoxon(score[a], score[b]).pvalue) if np.any(d) else 1.0}

    main_result = compare("aday_0", "taban_0")
    passed = main_result["mean_diff"] >= 0.5 and main_result["p"] < 0.05
    result = {"groups": len(complete), "mean": {v: float(s.mean()) for v, s in score.items()},
              "aday_0_vs_taban_0": main_result, "aday_0_vs_taban_tum": compare("aday_0", "taban_tum"),
              "decision": "dogrulandi: tam VQ-VAE egitimi baslatilir" if passed
              else "dogrulanmadi: tam egitim baslatilmaz, tasarim yeniden ele alinir"}
    with open(os.path.join(folder, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out-dir", default=EXP)
    p.add_argument("--analyse", action="store_true")
    args = p.parse_args()
    analyse(args) if args.analyse else make(args)


if __name__ == "__main__":
    main()
