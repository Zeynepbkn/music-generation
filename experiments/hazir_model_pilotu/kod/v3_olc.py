"""LoRA v3, step 4 (v3/on_kayit_v3.md): automatic safety check of v3 before the listening, no listening here.

PQ, KAD and E1 with the v2 definitions (v2_olc.windows, v2_olc.kad) for ace_sifir, v2 (ep100_g050, both from
v2/adaylar/) and v3 on the 40 ranking prompts. E1 training windows = the middle 60 s of all 3,001 train tracks
(v3/veri.csv); threshold = 99th percentile of the same value over the validation tracks.
Safety: E1 passes and PQ(v3) >= PQ(ace_sifir) - 0.25, else "v3 bozulma" and no listening.
Writes v3/olcumler/kontrol.json and kesitler.csv. Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/v3_olc.py"""
import csv
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import (ROOT, V2_BEST, V2_CANDIDATES, V2_MEASURES, V2_RANK_PROMPTS, V3_CLIPS, V3_CSV,  # noqa: E402
                   V3_MEASURES, load_prompts, v3_log)
from v2_olc import CLAP, CLAP_RATE, E1_SHARE, PQ_MARGIN, kad, windows  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split  # noqa: E402


def main():
    os.chdir(ROOT)
    log = v3_log()
    os.makedirs(V3_MEASURES, exist_ok=True)
    from transformers import ClapModel, ClapProcessor
    from audiobox_aesthetics.infer import initialize_predictor
    clap = ClapModel.from_pretrained(CLAP).to("cuda").eval()
    processor = ClapProcessor.from_pretrained(CLAP)
    aes = initialize_predictor()
    cache_path = os.path.join(V3_MEASURES, "gomme.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}
    v2_cache = np.load(os.path.join(V2_MEASURES, "gomme.npz"))  # validation windows and v2 clips, same definitions
    for k in v2_cache.files:
        if k.startswith(("val/", "aday/")):
            cache.setdefault(k, v2_cache[k])

    @torch.no_grad()
    def emb(key, make):
        if key not in cache:
            inputs = processor(audio=make(), sampling_rate=CLAP_RATE, return_tensors="pt").to("cuda")
            out = clap.get_audio_features(**inputs)
            out = getattr(out, "pooler_output", out)
            cache[key] = torch.nn.functional.normalize(out, dim=-1).cpu().numpy()
        return cache[key]

    pilot_and_ranking = {p["track_id"] for p in load_prompts()} | {p["track_id"] for p in load_prompts(V2_RANK_PROMPTS)}
    val = [r for r in load_split("data/manifests/tracks.csv", "validation") if not r.get("exclude_reason")]
    val_w = {}
    for r in val:
        total = librosa.get_duration(path=r["path"])
        val_w[r["track_id"]] = emb(f"val/{r['track_id']}", lambda: windows(r["path"], max(0.0, (total - 20) / 2), 20.0))
    ref = np.concatenate([w for t, w in val_w.items() if t not in pilot_and_ranking])
    d2 = (ref * ref).sum(1)[:, None] + (ref * ref).sum(1)[None, :] - 2 * ref @ ref.T
    sigma = float(np.median(np.sqrt(np.maximum(d2[np.triu_indices(len(ref), 1)], 0))))

    with open(V3_CSV, encoding="utf-8") as f:
        train = list(csv.DictReader(f))
    parts = []
    for n, r in enumerate(train):
        parts.append(emb(f"train/{r['track_id']}", lambda: windows(r["path"], float(r["offset"]), float(r["seconds"]))))
        if n % 500 == 499:
            np.savez(cache_path, **cache)
            log(f"v3_olc: train windows {n + 1}/{len(train)}")
    train_w = np.concatenate(parts)
    threshold = float(np.percentile([float((w @ train_w.T).max()) for w in val_w.values()], 99))
    np.savez(cache_path, **cache)
    log(f"v3_olc: reference {len(ref)} windows, sigma {sigma:.4f}; {len(train_w)} train windows, E1 threshold {threshold:.4f}")

    prompts = load_prompts(V2_RANK_PROMPTS)
    rows, res = [], {}
    sources = {"ace_sifir": ("aday/ace_sifir", os.path.join(V2_CANDIDATES, "ace_sifir")),
               "v2": (f"aday/{V2_BEST}", os.path.join(V2_CANDIDATES, V2_BEST)),
               "v3": ("v3/v3", os.path.join(V3_CLIPS, "v3"))}
    for name, (prefix, folder) in sources.items():
        paths = [os.path.join(folder, f"{p['clip']}.wav") for p in prompts]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} clips missing, e.g. {missing[0]}")
        w = [emb(f"{prefix}/{p['clip']}", lambda x=x: windows(x)) for p, x in zip(prompts, paths)]
        q = []
        for i in range(0, len(paths), 8):
            batch = []
            for x in paths[i:i + 8]:
                wav, sr = sf.read(x, dtype="float32", always_2d=True)
                batch.append({"path": torch.from_numpy(wav.T.copy()), "sample_rate": sr})
            q += [row["PQ"] for row in aes.forward(batch)]
        near = [float((x @ train_w.T).max()) for x in w]
        for p, value, nn in zip(prompts, q, near):
            rows.append({"condition": name, "clip": p["clip"], "style": p["style"], "PQ": value, "train_max_cos": nn})
        res[name] = {"PQ": float(np.mean(q)), "KAD": float(kad(np.concatenate(w), ref, sigma)),
                     "E1_over": int(sum(v > threshold for v in near))}
        res[name]["E1_fail"] = res[name]["E1_over"] > E1_SHARE * len(prompts)
        log(f"v3_olc: {name} PQ {res[name]['PQ']:.3f} KAD {res[name]['KAD']:.3f} E1 {res[name]['E1_over']}/{len(prompts)}")
    np.savez(cache_path, **cache)
    safe = not res["v3"]["E1_fail"] and res["v3"]["PQ"] >= res["ace_sifir"]["PQ"] - PQ_MARGIN
    summary = {"sigma": sigma, "E1_threshold": threshold, "train_windows": len(train_w), **res, "safe": safe,
               "decision": "listening" if safe else "v3 bozulma: no listening"}
    with open(os.path.join(V3_MEASURES, "kontrol.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(V3_MEASURES, "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"v3_olc: safe {safe} -> {summary['decision']}")


if __name__ == "__main__":
    main()
