"""Fine-level temperature test (no training), as pre-registered in
experiments/ince_seviye_sicaklik_testi_transformer_style10/on_kayit_karar_kurali.md.

Make (default): 2 validation tracks per style (random.Random(5) over track_id-sorted tracks) give the style tag and a real
reference clip. Full generation with transformer_style10, 20 s, CFG 3, top-k 250; level 0 at temperature 1, levels 1-3 at
1.0 / 0.8 / 0.6 / 0.4 (S10 / S08 / S06 / S04), same seed for all four. Flow renderer (seed 0) and Vocos.
Writes uretim.log (first line: sha256 of the pre-registration), kesitler/, olcumler/ (support only), the blind page
dinleme/sayfa and dinleme/cevap_anahtari.json.

--analyse: dinleme/puanlar.csv + the key -> dinleme/sonuc.json with the pre-registered decision (Holm-corrected Wilcoxon).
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
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.eval.audio_measures import MELODY, measure  # noqa: E402
from src.eval.coarse_level_test import PAGE  # noqa: E402
from src.eval.fine_filler_comparison import pick_tracks  # noqa: E402
from src.eval.vocoder_comparison import loudness_match  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

EXP = "experiments/ince_seviye_sicaklik_testi_transformer_style10"
PREREG = f"{EXP}/on_kayit_karar_kurali.md"
FINE_T = {"S10": 1.0, "S08": 0.8, "S06": 0.6, "S04": 0.4}
VERSIONS = ("gercek", *FINE_T)
SR = 22050


def make(args):
    os.makedirs(args.out_dir, exist_ok=True)
    log = open(os.path.join(args.out_dir, "uretim.log"), "w", encoding="utf-8")

    def say(text):
        print(text, flush=True)
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        log.flush()

    with open(PREREG, "rb") as f:
        say(f"preregistration {PREREG} sha256={hashlib.sha256(f.read()).hexdigest()}")
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = MusicTransformer(cfg["model"], len(cfg["tag_vocab"])).to(device).eval()
    model.load_state_dict(state["model"])
    renderer = TokenRenderer(cfg["renderer_checkpoint"], device)
    vocos = VocosVocoder(device=device)
    frames = round(args.seconds * FRAME_RATE)
    with open("configs/data.yaml", encoding="utf-8") as f:
        mel_dir = yaml.safe_load(f)["audio"]["mel_dir"]

    picked = pick_tracks(args.manifest, args.per_style, args.seed, set())
    tags = torch.cat([tag_ids([f"genre:{r['style']}"], cfg["tag_vocab"], cfg["data"]["max_tags"]) for r in picked]).to(device)
    tc = cfg["train"]
    say(f"checkpoint={args.checkpoint} step={state['step']} tracks={len(picked)} frames={frames} cfg={tc['cfg_scale']} "
        f"level0_T=1.0 top_k={tc['top_k']} seed={args.seed}")

    tokens = {}
    for v, t in FINE_T.items():
        temperature = torch.tensor([1.0] + [t] * (model.levels - 1), device=device).view(model.levels, 1)
        gen = torch.Generator(device=device).manual_seed(args.seed)
        tokens[v] = generate(model, tags, frames, tc["cfg_scale"], temperature, tc["top_k"], gen, args.seconds)
        say(f"generated {v}: levels 1-{model.levels - 1} at T={t}")

    audio_dir = os.path.join(args.out_dir, "kesitler")
    os.makedirs(audio_dir, exist_ok=True)
    rows, count = [], collections.Counter()
    for i, r in enumerate(picked):
        count[r["style"]] += 1
        row = {"clip": f"{r['style']}_{count[r['style']]:02d}", "track_id": r["track_id"], "style": r["style"]}
        mel = np.load(os.path.join(mel_dir, f"{r['track_id']}.npy"), mmap_mode="r")
        first = max(0, (mel.shape[1] - frames * 4) // 2)
        wavs = {"gercek": vocos(np.array(mel[:, first:first + frames * 4], dtype=np.float32))}
        for v in FINE_T:
            wavs[v] = vocos(renderer.render(tokens[v][i], "renderer", seed=0))
        for v, wav in wavs.items():
            sf.write(os.path.join(audio_dir, f"{row['clip']}_{v}.wav"), wav, SR, subtype="PCM_16")
            values, _, _ = measure(wav, SR)
            row.update({f"{v}_{k}": values[k] for k in MELODY})
        for v in FINE_T:
            row[f"{v}_codes_used_level1"] = int(tokens[v][i, 1].unique().numel())
        rows.append(row)
        say(f"rendered {row['clip']} {row['track_id']}")

    os.makedirs(os.path.join(args.out_dir, "olcumler"), exist_ok=True)
    with open(os.path.join(args.out_dir, "olcumler", "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"checkpoint": args.checkpoint, "tracks": len(rows), "seconds": args.seconds, "seed": args.seed}
    for k in MELODY:
        summary[k] = {v: float(np.mean([r[f"{v}_{k}"] for r in rows])) for v in VERSIONS}
    summary["codes_used_level1"] = {v: float(np.mean([r[f"{v}_codes_used_level1"] for r in rows])) for v in FINE_T}
    with open(os.path.join(args.out_dir, "olcumler", "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    page_dir = os.path.join(args.out_dir, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    rng = random.Random(args.seed)
    order_rows = list(rows)
    rng.shuffle(order_rows)
    items, key = [], {}
    for n, row in enumerate(order_rows, start=1):
        item = f"grup{n:02d}"
        order = list(VERSIONS)
        rng.shuffle(order)
        clips = []
        for letter, v in zip("VWXYZ", order):
            wav, _ = sf.read(os.path.join(audio_dir, f"{row['clip']}_{v}.wav"), dtype="float32")
            sf.write(os.path.join(page_dir, "audio", f"{item}_{letter}.wav"), loudness_match(wav, SR), SR, subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{item}_{letter}.wav"})
            key[f"{item}_{letter}"] = {"version": v, "clip": row["clip"], "track_id": row["track_id"], "style": row["style"]}
        items.append({"id": item, "style": row["style"], "clips": clips})
    html = PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)).replace('"coarse-level-test"', '"ince-sicaklik"')
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(args.out_dir, "dinleme", "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    say(f"listening groups={len(items)} -> {page_dir}")


def holm(pvalues):
    """Holm step-down adjusted p values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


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
                "lower": int((d < 0).sum()), "p": p}

    candidates = ("S08", "S06", "S04")
    main_result = {c: compare(c, "S10") for c in candidates}
    for c, p in zip(candidates, holm([main_result[c]["p"] for c in candidates])):
        main_result[c]["p_holm"] = p
        main_result[c]["significant_better"] = bool(main_result[c]["mean_diff"] >= 0.5 and p < 0.05)
    winners = [c for c in candidates if main_result[c]["significant_better"]]
    if winners:
        best = max(winners, key=lambda c: (score[c].mean(), FINE_T[c]))
        decision = f"yeni degerlendirme ayari: ince seviye sicakligi {FINE_T[best]} ({best})"
    else:
        best, decision = "S10", "hicbir aday anlamli iyi degil: bugunku ayar (1.0) kalir"
    result = {"groups": len(complete), "mean": {v: float(s.mean()) for v, s in score.items()},
              "vs_S10": main_result, "vs_gercek": {v: compare(v, "gercek") for v in FINE_T},
              "chosen": best, "chosen_fine_temperature": FINE_T[best], "decision": decision}
    with open(os.path.join(folder, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="experiments/transformer_style10/checkpoints/best.pt")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--per-style", type=int, default=2)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--out-dir", default=EXP)
    p.add_argument("--analyse", action="store_true")
    args = p.parse_args()
    analyse(args) if args.analyse else make(args)


if __name__ == "__main__":
    main()
