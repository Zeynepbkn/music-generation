"""Stage 2 test, as pre-registered in experiments/asama2_ince_seviye_modeli/on_kayit_karar_kurali.md.

Make (default): 4 validation tracks per style (random.Random(1) over track_id-sorted tracks), leaving out the 40 tracks of
the coarse-level test and the 4 training-sample tracks. The middle 30 s of each, in three versions:
  gercek  all 4 levels real
  eski    level 0 real, levels 1-3 from transformer_style10 (forced level 0; CFG 3, T 1.0, top-k 250)
  yeni    level 0 real, levels 1-3 from the stage 2 model (sampling settings from its config)
All through the flow renderer (seed 0) and Vocos. Writes kesitler/<style>_<n>_<version>.wav, olcumler/kesitler.csv and
olcumler/ozet.json (log-STFT distance to gercek, chroma clarity, pitch change, token overlap with the real levels;
support only), and the blind page dinleme/sayfa with dinleme/cevap_anahtari.json.

--analyse: dinleme/puanlar.csv + the key -> dinleme/sonuc.json with the pre-registered decision.
"""
import argparse
import collections
import csv
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.eval.audio_measures import MELODY, measure  # noqa: E402
from src.eval.coarse_level_test import PAGE  # noqa: E402
from src.eval.vocoder_comparison import loudness_match  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.fine_causal import FineCausal, generate_fine  # noqa: E402
from src.models.fine_filler import FineFiller, fill  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_fine_filler import pick_sample_tracks  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402
from src.train.train_vocos import stft_distance  # noqa: E402

VERSIONS = ("gercek", "eski", "yeni")
EXP = "experiments/asama2_nedensel_ince_seviye_modeli"  # "yeni" since the pre-registration amendment of 9 Nov 2026
COARSE_TEST = "experiments/kaba_seviye_testi_transformer_style10/olcumler/kesitler.csv"
SR = 22050


def pick_tracks(manifest, per_style, seed, exclude):
    by_style = collections.defaultdict(list)
    for r in sorted(load_split(manifest, "validation"), key=lambda r: r["track_id"]):
        if r["track_id"] not in exclude:
            by_style[r["style"]].append(r)
    rng = random.Random(seed)
    return [r for s in sorted(by_style) for r in rng.sample(by_style[s], per_style)]


def make(args):
    device = torch.device("cuda")
    old_state = torch.load(args.old, map_location="cpu", weights_only=False)
    ocfg = old_state["config"]
    old = MusicTransformer(ocfg["model"], len(ocfg["tag_vocab"])).to(device).eval()
    old.load_state_dict(old_state["model"])
    new_state = torch.load(args.new, map_location="cpu", weights_only=False)
    ncfg = new_state["config"]
    causal = ncfg["model"].get("type") == "causal"
    new = (FineCausal if causal else FineFiller)(ncfg["model"], len(ncfg["tag_vocab"])).to(device).eval()
    new.load_state_dict(new_state["model"])
    renderer = TokenRenderer(ncfg["renderer_checkpoint"], device)
    vocos = VocosVocoder(device=device)
    frames = round(args.seconds * FRAME_RATE)

    with open(COARSE_TEST, encoding="utf-8") as f:
        exclude = {r["track_id"] for r in csv.DictReader(f)}
    val_rows = load_split(args.manifest, "validation")
    exclude |= {r["track_id"] for r in pick_sample_tracks(val_rows, ncfg["train"]["sample_styles"], ncfg["seed"])}
    picked = pick_tracks(args.manifest, args.per_style, args.seed, exclude)
    real = []
    for r in picked:
        t = np.load(os.path.join(args.token_dir, f"{r['track_id']}.npy")).astype(np.int64)
        start = max(0, (t.shape[1] - frames) // 2)
        real.append(torch.from_numpy(t[:, start:start + frames]))
    real = torch.stack(real).to(device)
    otags = torch.cat([tag_ids([f"genre:{r['style']}"], ocfg["tag_vocab"], ocfg["data"]["max_tags"]) for r in picked]).to(device)
    nindex = {t: i + 1 for i, t in enumerate(ncfg["tag_vocab"])}
    ntags = torch.tensor([[nindex[f"genre:{r['style']}"]] for r in picked], device=device)
    tc, sc = ocfg["train"], ncfg["sampling"]
    print(f"tracks={len(picked)} frames={frames} old: cfg={tc['cfg_scale']} T={tc['temperature']} top_k={tc['top_k']} | "
          f"new: {sc}", flush=True)

    tokens = {"gercek": real}
    eski, yeni = [], []
    for i in range(0, len(picked), args.batch):
        gen = torch.Generator(device=device).manual_seed(args.seed + i)
        eski.append(generate(old, otags[i:i + args.batch], frames, tc["cfg_scale"], tc["temperature"], tc["top_k"], gen,
                             args.seconds, forced=real[i:i + args.batch, :1]))
        gen = torch.Generator(device=device).manual_seed(args.seed + i)
        if causal:
            yeni.append(generate_fine(new, real[i:i + args.batch, 0], ntags[i:i + args.batch], sc["cfg_scale"],
                                      sc["temperature"], sc["top_k"], gen))
        else:
            yeni.append(fill(new, real[i:i + args.batch, 0], ntags[i:i + args.batch], sc["steps"], sc["temperature"],
                             sc["top_k"], gen, sc["cfg_scale"]))
    tokens["eski"], tokens["yeni"] = torch.cat(eski), torch.cat(yeni)
    for v in ("eski", "yeni"):
        assert torch.equal(tokens[v][:, 0], real[:, 0])

    audio_dir = os.path.join(args.out_dir, "kesitler")
    os.makedirs(audio_dir, exist_ok=True)
    rows, count = [], collections.Counter()
    for i, r in enumerate(picked):
        count[r["style"]] += 1
        row = {"clip": f"{r['style']}_{count[r['style']]:02d}", "track_id": r["track_id"], "style": r["style"]}
        wavs = {}
        for v in VERSIONS:
            wavs[v] = vocos(renderer.render(tokens[v][i], "renderer", seed=0))
            sf.write(os.path.join(audio_dir, f"{row['clip']}_{v}.wav"), wavs[v], SR, subtype="PCM_16")
            values, _, _ = measure(wavs[v], SR)
            row.update({f"{v}_{k}": values[k] for k in MELODY})
        ref = torch.from_numpy(wavs["gercek"]).to(device)
        for v in ("eski", "yeni"):
            n = min(len(ref), len(wavs[v]))
            row[f"{v}_stft_to_gercek"] = stft_distance(torch.from_numpy(wavs[v][:n]).to(device), ref[:n])
            for q in range(1, 4):
                row[f"{v}_level{q}_match"] = float((tokens[v][i, q] == real[i, q]).float().mean())
        rows.append(row)
        print(row["clip"], round(row["eski_stft_to_gercek"], 3), round(row["yeni_stft_to_gercek"], 3), flush=True)

    os.makedirs(os.path.join(args.out_dir, "olcumler"), exist_ok=True)
    with open(os.path.join(args.out_dir, "olcumler", "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"old_checkpoint": args.old, "new_checkpoint": args.new, "new_step": new_state["step"],
               "tracks": len(rows), "seconds": args.seconds, "seed": args.seed}
    for k in ("stft_to_gercek", "level1_match", "level2_match", "level3_match"):
        e, y = np.array([r[f"eski_{k}"] for r in rows]), np.array([r[f"yeni_{k}"] for r in rows])
        summary[k] = {"eski": float(e.mean()), "yeni": float(y.mean()), "p_yeni_vs_eski": float(wilcoxon(y, e).pvalue)}
    for k in MELODY:
        vals = {v: np.array([r[f"{v}_{k}"] for r in rows]) for v in VERSIONS}
        summary[k] = {"mean": {v: float(x.mean()) for v, x in vals.items()},
                      "p_yeni_vs_eski": float(wilcoxon(vals["yeni"], vals["eski"]).pvalue),
                      "p_yeni_vs_gercek": float(wilcoxon(vals["yeni"], vals["gercek"]).pvalue)}
    with open(os.path.join(args.out_dir, "olcumler", "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    page_dir = os.path.join(args.out_dir, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    rng = random.Random(args.seed)
    order_rows = list(rows)
    rng.shuffle(order_rows)  # styles mixed through the page
    items, key = [], {}
    for n, row in enumerate(order_rows, start=1):
        item = f"grup{n:02d}"
        order = list(VERSIONS)
        rng.shuffle(order)
        clips = []
        for letter, v in zip("XYZ", order):
            wav, _ = sf.read(os.path.join(audio_dir, f"{row['clip']}_{v}.wav"), dtype="float32")
            sf.write(os.path.join(page_dir, "audio", f"{item}_{letter}.wav"), loudness_match(wav, SR), SR, subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{item}_{letter}.wav"})
            key[f"{item}_{letter}"] = {"version": v, "clip": row["clip"], "track_id": row["track_id"], "style": row["style"]}
        items.append({"id": item, "style": row["style"], "clips": clips})
    html = PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)).replace('"coarse-level-test"', '"asama2-melodi"')
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(args.out_dir, "dinleme", "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    print(f"listening groups={len(items)} -> {page_dir}")


def analyse(args):
    folder = os.path.join(args.out_dir, "dinleme")
    with open(os.path.join(folder, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(os.path.join(folder, "puanlar.csv"), encoding="utf-8-sig") as f:
        ratings = {r["id"]: int(r["melodi"]) for r in csv.DictReader(f) if r["melodi"]}
    groups = collections.defaultdict(dict)
    for clip, info in key.items():
        if clip in ratings:
            groups[(info["clip"], info["style"])][info["version"]] = ratings[clip]
    complete = {g: v for g, v in groups.items() if len(v) == 3}
    score = {v: np.array([complete[g][v] for g in complete]) for v in VERSIONS}
    diff = score["yeni"] - score["eski"]
    p = float(wilcoxon(score["yeni"], score["eski"]).pvalue) if np.any(diff) else 1.0
    mean = float(diff.mean())
    if mean >= 0.5 and p < 0.05:
        decision = "basarili: 2. asama melodiyi daha iyi koruyor, 1. asamaya gecilir"
    elif mean <= -0.5 and p < 0.05:
        decision = "daha kotu: tasarim gozden gecirilir"
    else:
        decision = "fark gosterilemedi: 1. asamaya gecmeden durulur, neden incelenir"

    def compare(a, b):
        d = score[a] - score[b]
        return {"mean_diff": float(d.mean()), "higher": int((d > 0).sum()), "equal": int((d == 0).sum()),
                "lower": int((d < 0).sum()), "p": float(wilcoxon(score[a], score[b]).pvalue) if np.any(d) else 1.0}

    by_style = collections.defaultdict(lambda: collections.defaultdict(list))
    for (clip, style), v in complete.items():
        for name, s in v.items():
            by_style[style][name].append(s)
    result = {"groups": len(complete), "mean": {v: float(s.mean()) for v, s in score.items()},
              "yeni_vs_eski": compare("yeni", "eski"), "yeni_vs_gercek": compare("yeni", "gercek"),
              "eski_vs_gercek": compare("eski", "gercek"),
              "by_style": {s: {v: float(np.mean(x)) for v, x in d.items()} for s, d in sorted(by_style.items())},
              "rule": "yeni-eski >= +0.5 ve p < 0.05 -> basarili; <= -0.5 ve p < 0.05 -> daha kotu; aksi -> fark yok",
              "decision": decision}
    with open(os.path.join(folder, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", default="experiments/transformer_style10/checkpoints/best.pt")
    p.add_argument("--new", default=f"{EXP}/checkpoints/best.pt")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--token-dir", default="data/cache/tokens/vqvae_rvq4_x4_main")
    p.add_argument("--per-style", type=int, default=4)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--out-dir", default=EXP)
    p.add_argument("--analyse", action="store_true")
    args = p.parse_args()
    analyse(args) if args.analyse else make(args)


if __name__ == "__main__":
    main()
