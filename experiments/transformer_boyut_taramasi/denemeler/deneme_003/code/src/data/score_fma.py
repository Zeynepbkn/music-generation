"""Score downloaded FMA tracks by how much they sound like the listener's "suitable" picks and our train set.

Each track is embedded with a music CLAP model (three 10 s windows at 25/50/75 % of the track,
averaged). Three scores are compared against the listening ratings by leave-one-out AUC:
  - rated:  logistic regression on the embeddings of the rated clips (ok = 1, no/vocal = 0)
  - train:  cosine similarity to the centroid of our current train tracks of the same style
  - text:   zero-shot "calm instrumental" minus the best of the unwanted text prompts
Outputs data/manifests/fma_scores.csv (one row per track) and an evaluation JSON.
"""
import argparse
import csv
import json
import os
import random

import librosa
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import ClapModel, ClapProcessor

MODEL = "laion/larger_clap_music"
RATE, WINDOW_S = 48000, 10.0
GOOD_TEXT = "calm relaxing instrumental music"
BAD_TEXTS = ["a person singing or rapping, vocals with lyrics", "harsh noise, drone, experimental sound art",
             "energetic loud dance music with heavy beats", "low quality amateur recording"]


def windows(path):
    duration = librosa.get_duration(path=path)
    clips = []
    for frac in (0.25, 0.5, 0.75):
        start = max(0.0, min(duration - WINDOW_S, frac * duration - WINDOW_S / 2))
        y, _ = librosa.load(path, sr=RATE, mono=True, offset=start, duration=WINDOW_S)
        if len(y) > RATE:
            clips.append(y)
    if not clips:
        raise ValueError("no audio")
    return clips


@torch.no_grad()
def embed_audio(model, processor, paths, device, cache):
    out = {}
    for i, (key, path) in enumerate(paths.items(), 1):
        if key in cache:
            out[key] = cache[key]
            continue
        try:
            clips = windows(path)
        except Exception as e:  # unreadable file: reported, left unscored
            print(f"skip {key}: {e}", flush=True)
            continue
        inputs = processor(audio=clips, sampling_rate=RATE, return_tensors="pt").to(device)
        e = model.get_audio_features(**inputs).pooler_output.mean(0)  # pooler_output: normalised projections
        out[key] = torch.nn.functional.normalize(e, dim=0).cpu().numpy()
        if i % 100 == 0:
            print(f"{i}/{len(paths)} embedded", flush=True)
    return out


def loo_auc(x, y, c):
    scores = np.zeros(len(y))
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        clf = LogisticRegression(C=c, max_iter=2000).fit(x[mask], y[mask])
        scores[i] = clf.predict_proba(x[i:i + 1])[0, 1]
    return roc_auc_score(y, scores), scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--downloads", default="data/manifests/fma_downloads.csv")
    p.add_argument("--ratings", default="experiments/veri_kontrolleri/fma_dinleme/puanlar.csv")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--train-per-style", type=int, default=40, help="train tracks per style for the reference centroid")
    p.add_argument("--cache", default="data/cache/clap_embeddings.npz")
    p.add_argument("--out", default="data/manifests/fma_scores.csv")
    p.add_argument("--eval-out", default="experiments/veri_kontrolleri/fma_dinleme/benzerlik_degerlendirme.json")
    args = p.parse_args()

    with open(args.downloads, encoding="utf-8") as f:
        fma = list(csv.DictReader(f))
    with open(args.ratings, encoding="utf-8-sig") as f:
        ratings = {r["track_id"]: r["rating"] for r in csv.DictReader(f) if r["rating"]}
    with open(args.manifest, encoding="utf-8") as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    rng = random.Random(0)
    ref = {}
    for style in sorted({r["style"] for r in train}):
        rows = [r for r in train if r["style"] == style]
        ref |= {r["track_id"]: r for r in rng.sample(rows, min(args.train_per_style, len(rows)))}

    cache = {}
    if os.path.exists(args.cache):
        cache = dict(np.load(args.cache))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClapModel.from_pretrained(MODEL).to(device).eval()
    processor = ClapProcessor.from_pretrained(MODEL)
    paths = {r["track_id"]: r["path"] for r in fma} | {k: r["path"] for k, r in ref.items()}
    emb = embed_audio(model, processor, paths, device, cache)
    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    np.savez(args.cache, **emb)

    with torch.no_grad():
        t = processor(text=[GOOD_TEXT] + BAD_TEXTS, return_tensors="pt", padding=True).to(device)
        text = model.get_text_features(**t).pooler_output.cpu().numpy()
    centroid = {}
    for style in {r["style"] for r in ref.values()}:
        v = np.mean([emb[k] for k, r in ref.items() if r["style"] == style and k in emb], axis=0)
        centroid[style] = v / np.linalg.norm(v)

    scored = [r for r in fma if r["track_id"] in emb]
    x_all = np.stack([emb[r["track_id"]] for r in scored])
    sims = x_all @ text.T
    for r, s, x in zip(scored, sims, x_all):
        r["text_score"] = float(s[0] - s[1:].max())
        r["vocal_sim"] = float(s[1] - s[0])
        r["train_sim"] = float(x @ centroid[r["style"]])

    rated = [r for r in scored if r["track_id"] in ratings]
    y = np.array([ratings[r["track_id"]] == "ok" for r in rated], dtype=int)
    x = np.stack([emb[r["track_id"]] for r in rated])
    report = {"rated": len(rated), "ok": int(y.sum())}
    best_c, best_auc = None, -1
    for c in (0.1, 0.3, 1.0, 3.0, 10.0):
        auc, _ = loo_auc(x, y, c)
        report[f"rated_auc_C{c}"] = round(auc, 3)
        if auc > best_auc:
            best_c, best_auc = c, auc
    report["train_sim_auc"] = round(roc_auc_score(y, [r["train_sim"] for r in rated]), 3)
    report["text_auc"] = round(roc_auc_score(y, [r["text_score"] for r in rated]), 3)
    vocal = np.array([ratings[r["track_id"]] == "vocal" for r in rated], dtype=int)
    report["vocal_auc"] = round(roc_auc_score(vocal, [r["vocal_sim"] for r in rated]), 3) if vocal.any() else None

    # combined score: rated-clip classifier (out-of-sample for rated tracks) plus train similarity, both as ranks
    _, loo_scores = loo_auc(x, y, best_c)
    clf = LogisticRegression(C=best_c, max_iter=2000).fit(x, y)
    p_ok = clf.predict_proba(x_all)[:, 1]
    loo = {r["track_id"]: s for r, s in zip(rated, loo_scores)}
    for r, pr in zip(scored, p_ok):
        r["p_ok"] = float(loo.get(r["track_id"], pr))
    ranks = lambda v: np.argsort(np.argsort(v)) / (len(v) - 1)
    combined = (ranks(np.array([r["p_ok"] for r in scored])) + ranks(np.array([r["train_sim"] for r in scored]))) / 2
    for r, c in zip(scored, combined):
        r["score"] = float(c)
    report["combined_auc"] = round(roc_auc_score(y, [r["score"] for r in rated]), 3)
    report["best_C"] = best_c
    print(json.dumps(report, indent=1))

    with open(args.eval_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    fields = ["track_id", "style", "artist", "title", "genres", "rating", "p_ok", "train_sim", "text_score", "vocal_sim",
              "score"]
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(scored, key=lambda r: -r["score"]):
            w.writerow({**r, "rating": ratings.get(r["track_id"], "")})


if __name__ == "__main__":
    main()
