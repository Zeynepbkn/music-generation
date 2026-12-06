"""Level ladder test (no training), as pre-registered in
experiments/seviye_merdiveni_testi_transformer_style10/on_kayit_karar_kurali.md.

Make (default): 2 validation tracks per style (random.Random(2) over track_id-sorted tracks), leaving out the tracks of
the coarse-level test, the stage 2 test and the 4 training-sample tracks. The middle 30 s of each, in five versions:
  G  all 4 levels real
  C  levels 0-2 real, level 3 from transformer_style10
  B  levels 0-1 real, levels 2-3 generated
  A  level 0 real, levels 1-3 generated
  E  level 0 only: the renderer gets nothing else
Generation with generate(forced=...), CFG 3, T 1.0, top-k 250; all through the flow renderer (seed 0) and Vocos.
Writes uretim.log (first line: sha256 of the pre-registration), kesitler/, olcumler/ (support only) and the blind page
dinleme/sayfa with dinleme/cevap_anahtari.json.

--analyse: dinleme/puanlar.csv + the key -> dinleme/sonuc.json with the pre-registered decisions.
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
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.eval.audio_measures import MELODY, measure  # noqa: E402
from src.eval.coarse_level_test import PAGE  # noqa: E402
from src.eval.fine_filler_comparison import pick_tracks  # noqa: E402
from src.eval.vocoder_comparison import loudness_match  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_fine_filler import pick_sample_tracks  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

EXP = "experiments/seviye_merdiveni_testi_transformer_style10"
PREREG = f"{EXP}/on_kayit_karar_kurali.md"
EARLIER_TESTS = ("experiments/kaba_seviye_testi_transformer_style10/olcumler/kesitler.csv",
                 "experiments/asama2_nedensel_ince_seviye_modeli/olcumler/kesitler.csv")
VERSIONS = ("G", "C", "B", "A", "E")
REAL_LEVELS = {"C": 3, "B": 2, "A": 1}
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

    exclude = set()
    for path in EARLIER_TESTS:
        with open(path, encoding="utf-8") as f:
            exclude |= {r["track_id"] for r in csv.DictReader(f)}
    with open("configs/fine_causal.yaml", encoding="utf-8") as f:
        fine = yaml.safe_load(f)
    val_rows = load_split(args.manifest, "validation")
    exclude |= {r["track_id"] for r in pick_sample_tracks(val_rows, fine["train"]["sample_styles"], fine["seed"])}
    picked = pick_tracks(args.manifest, args.per_style, args.seed, exclude)
    real = []
    for r in picked:
        t = np.load(os.path.join(args.token_dir, f"{r['track_id']}.npy")).astype(np.int64)
        start = max(0, (t.shape[1] - frames) // 2)
        real.append(torch.from_numpy(t[:, start:start + frames]))
    real = torch.stack(real).to(device)
    tags = torch.cat([tag_ids([f"genre:{r['style']}"], cfg["tag_vocab"], cfg["data"]["max_tags"]) for r in picked]).to(device)
    tc = cfg["train"]
    say(f"checkpoint={args.checkpoint} step={state['step']} tracks={len(picked)} excluded={len(exclude)} frames={frames} "
        f"cfg={tc['cfg_scale']} T={tc['temperature']} top_k={tc['top_k']} seed={args.seed}")

    tokens = {"G": real, "E": real[:, :1]}
    for v, known in REAL_LEVELS.items():
        gen = torch.Generator(device=device).manual_seed(args.seed)
        tokens[v] = generate(model, tags, frames, tc["cfg_scale"], tc["temperature"], tc["top_k"], gen, args.seconds,
                             forced=real[:, :known])
        assert torch.equal(tokens[v][:, :known], real[:, :known])
        say(f"generated {v}: levels 0-{known - 1} real")

    audio_dir = os.path.join(args.out_dir, "kesitler")
    os.makedirs(audio_dir, exist_ok=True)
    rows, count = [], collections.Counter()
    for i, r in enumerate(picked):
        count[r["style"]] += 1
        row = {"clip": f"{r['style']}_{count[r['style']]:02d}", "track_id": r["track_id"], "style": r["style"]}
        for v in VERSIONS:
            wav = vocos(renderer.render(tokens[v][i], "renderer", seed=0))
            sf.write(os.path.join(audio_dir, f"{row['clip']}_{v}.wav"), wav, SR, subtype="PCM_16")
            values, _, _ = measure(wav, SR)
            row.update({f"{v}_{k}": values[k] for k in MELODY})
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
    html = PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)).replace('"coarse-level-test"', '"seviye-merdiveni"')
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
        mean = float(d.mean())
        return {"mean_diff": mean, "higher": int((d > 0).sum()), "equal": int((d == 0).sum()), "lower": int((d < 0).sum()),
                "p": p, "significant": bool(abs(mean) >= 0.5 and p < 0.05)}

    valid = compare("G", "A")
    steps = {"A->B (1. seviye)": compare("B", "A"), "B->C (2. seviye)": compare("C", "B"),
             "C->G (3. seviye)": compare("G", "C")}
    up = [k for k, s in steps.items() if s["significant"] and s["mean_diff"] > 0]
    e = compare("E", "A")
    if not (valid["significant"] and valid["mean_diff"] > 0):
        d1 = d2 = "gecersiz: G - A anlamli degil"
    else:
        if up == ["A->B (1. seviye)"]:
            d1 = "kayip 1. seviyede: Transformer 0-1. seviyeyi uretir, renderer 0-1. seviyeyle yeniden egitilir"
        elif up:
            d1 = f"kayip daha ince seviyelerde de var ({', '.join(up)}): renderer gereken seviyeye kadar gercek token'la egitilir"
        else:
            d1 = "kayip seviyelere yayilmis: Karar 2'ye bakilir"
        if e["significant"] and e["mean_diff"] > 0:
            d2 = "uretilen ince seviyeler zarar veriyor: token olarak uretilmemeli"
        elif e["significant"]:
            d2 = "bu renderer ince seviyeler olmadan calisamiyor: renderer yeniden egitilmeden hukum verilemez"
        else:
            d2 = "uretilen ince seviyelerin faydasi gosterilemedi"
    result = {"groups": len(complete), "mean": {v: float(s.mean()) for v, s in score.items()},
              "validity_G_vs_A": valid, "steps": steps, "E_vs_A": e, "decision_1": d1, "decision_2": d2}
    with open(os.path.join(folder, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="experiments/transformer_style10/checkpoints/best.pt")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--token-dir", default="data/cache/tokens/vqvae_rvq4_x4_main")
    p.add_argument("--per-style", type=int, default=2)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--out-dir", default=EXP)
    p.add_argument("--analyse", action="store_true")
    args = p.parse_args()
    analyse(args) if args.analyse else make(args)


if __name__ == "__main__":
    main()
