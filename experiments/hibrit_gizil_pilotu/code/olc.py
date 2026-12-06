"""Hybrid pilot, step 5 (on_kayit_karar_kurali.md §5): the safety check before the listening, no listening here.

E1 with the LoRA v2/v3 definition: CLAP (laion/larger_clap_music) 10 s windows of each 20 s clip; a clip's value is
its highest cosine to the train windows (the middle 60 s of all 3,001 train tracks, as in v3/veri.csv); the threshold
is the 99th percentile of the same value over the validation tracks (middle 20 s). More than 20 % of the 40 clips over
the threshold -> "ezberleme", no listening. Train and validation embeddings are read from
hazir_model_pilotu/v3/olcumler/gomme.npz (same definitions, never written to); our clips get their own cache.
Reported, not part of the decision: PQ and KAD (reference = validation tracks outside the pilot and ranking prompts),
next to ace_sifir on the same 40 ranking prompts (v2/adaylar/ace_sifir, full captions; the hybrid only gets the style).
Writes olcumler/kontrol.json and olcumler/kesitler.csv. Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hibrit_gizil_pilotu/kod/olc.py"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CHECK_CLIPS, MEASURES, PILOT, PILOT_PROMPTS, RANK_PROMPTS, ROOT, Log  # noqa: E402

E1_SHARE = 0.2  # §5, same as LoRA v2/v3 (v2_olc.E1_SHARE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=CHECK_CLIPS, help="code test only: another clip folder")
    p.add_argument("--cikti", default=MEASURES, help="code test only: another output folder")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    # the pretrained pilot's helpers, imported against its own ortak (both pilots have a module called ortak)
    ours = sys.modules.pop("ortak")
    sys.path.insert(0, os.path.join(PILOT, "kod"))
    from v2_olc import CLAP, CLAP_RATE, kad, windows  # noqa: E402
    sys.modules["ortak"] = ours
    from transformers import ClapModel, ClapProcessor
    from audiobox_aesthetics.infer import initialize_predictor

    os.makedirs(args.cikti, exist_ok=True)
    shared = np.load(os.path.join(PILOT, "v3", "olcumler", "gomme.npz"))
    cache_path = os.path.join(args.cikti, "gomme.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}
    clap = ClapModel.from_pretrained(CLAP).to("cuda").eval()
    processor = ClapProcessor.from_pretrained(CLAP)
    aes = initialize_predictor()

    @torch.no_grad()
    def emb(key, path):
        if key not in cache:
            inputs = processor(audio=windows(path), sampling_rate=CLAP_RATE, return_tensors="pt").to("cuda")
            out = clap.get_audio_features(**inputs)
            out = getattr(out, "pooler_output", out)
            cache[key] = torch.nn.functional.normalize(out, dim=-1).cpu().numpy()
        return cache[key]

    used = set()
    for path in (PILOT_PROMPTS, RANK_PROMPTS):
        with open(path, encoding="utf-8") as f:
            used |= {x["track_id"] for x in json.load(f)}
    val = {k[4:]: shared[k] for k in shared.files if k.startswith("val/")}
    train_w = np.concatenate([shared[k] for k in shared.files if k.startswith("train/")])
    if len(val) != 299 or sum(k.startswith("train/") for k in shared.files) != 3001:
        raise SystemExit("olc: v3 embedding cache is not the full 299 validation / 3,001 train tracks")
    ref = np.concatenate([w for t, w in val.items() if t not in used])
    d2 = (ref * ref).sum(1)[:, None] + (ref * ref).sum(1)[None, :] - 2 * ref @ ref.T
    sigma = float(np.median(np.sqrt(np.maximum(d2[np.triu_indices(len(ref), 1)], 0))))
    threshold = float(np.percentile([float((w @ train_w.T).max()) for w in val.values()], 99))
    log(f"olc: reference {len(ref)} windows, sigma {sigma:.4f}; {len(train_w)} train windows, E1 threshold {threshold:.4f}")

    with open(RANK_PROMPTS, encoding="utf-8") as f:
        prompts = json.load(f)
    sources = {"hibrit": ("hibrit", args.kesitler), "ace_sifir": ("aday/ace_sifir", os.path.join(PILOT, "v2", "adaylar", "ace_sifir"))}
    rows, res = [], {}
    for name, (prefix, folder) in sources.items():
        paths = [os.path.join(folder, f"{x['clip']}.wav") for x in prompts]
        missing = [x for x in paths if not os.path.exists(x)]
        if missing:
            raise SystemExit(f"olc: {name}: {len(missing)} clips missing, e.g. {missing[0]}")
        w = [shared[f"{prefix}/{x['clip']}"] if f"{prefix}/{x['clip']}" in shared.files else emb(f"{prefix}/{x['clip']}", path)
             for x, path in zip(prompts, paths)]
        q = []
        for i in range(0, len(paths), 8):
            batch = []
            for path in paths[i:i + 8]:
                wav, sr = sf.read(path, dtype="float32", always_2d=True)
                batch.append({"path": torch.from_numpy(wav.T.copy()), "sample_rate": sr})
            q += [r["PQ"] for r in aes.forward(batch)]
        near = [float((x @ train_w.T).max()) for x in w]
        for x, value, nn in zip(prompts, q, near):
            rows.append({"condition": name, "clip": x["clip"], "style": x["style"], "PQ": value, "train_max_cos": nn,
                         "over_E1_threshold": nn > threshold})
        res[name] = {"PQ": float(np.mean(q)), "KAD": float(kad(np.concatenate(w), ref, sigma)),
                     "E1_over": int(sum(v > threshold for v in near)), "train_max_cos_mean": float(np.mean(near))}
        log(f"olc: {name} PQ {res[name]['PQ']:.3f} KAD {res[name]['KAD']:.3f} E1 {res[name]['E1_over']}/{len(prompts)}")
    np.savez(cache_path, **cache)
    fail = res["hibrit"]["E1_over"] > E1_SHARE * len(prompts)
    summary = {"sigma": sigma, "E1_threshold": threshold, "E1_limit": E1_SHARE * len(prompts),
               "train_windows": len(train_w), **res, "listening": not fail,
               "decision": "ezberleme: no listening" if fail else "E1 passed: listening"}
    with open(os.path.join(args.cikti, "kontrol.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.cikti, "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    log(f"olc: E1 {res['hibrit']['E1_over']}/{len(prompts)} (limit > {E1_SHARE * len(prompts):.0f}) -> {summary['decision']}")


if __name__ == "__main__":
    main()
