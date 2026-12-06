"""LoRA v2, steps 4-5 (v2/on_kayit_v2.md): automatic measures, metric checks S1/S2 and the choice of 2 candidates.

PQ = Audiobox Aesthetics production quality (mean over clips). KAD = unbiased MMD^2 x 1000 with an RBF kernel between
CLAP (laion/larger_clap_music) 10 s window embeddings of a condition's clips and the reference windows (middle 20 s of
every validation track that is neither a pilot prompt nor a ranking prompt); sigma = median pairwise reference distance.
E1 = clips whose highest window cosine to the LoRA training windows exceeds the 99th percentile of the same value over
all validation tracks; a candidate with > 20 % such clips is out.
S1/S2 use only clips the listener already rated (pilot main test and diagnostic test), no new listening.
Writes v2/olcumler/kesitler.csv, v2/olcumler/siralama.json, v2/olcumler/gomme.npz (cache).
Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/v2_olc.py"""
import csv
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import (CLIPS, LISTEN, LORA_CSV, LORA_DATA, ROOT, V2_CANDIDATES, V2_MEASURES, V2_RANK_PROMPTS,  # noqa: E402
                   load_prompts, v2_log)

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split  # noqa: E402

CLAP, CLAP_RATE, WIN = "laion/larger_clap_music", 48000, 10.0
PQ_MARGIN, E1_SHARE = 0.25, 0.2


def windows(path, offset=0.0, seconds=None):
    y, _ = librosa.load(path, sr=CLAP_RATE, mono=True, offset=offset, duration=seconds)
    step = int(WIN * CLAP_RATE)
    return [y[i:i + step] for i in range(0, len(y) - step + 1, step)]


def kad(x, y, sigma):
    def k(a, b):
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return np.exp(-np.maximum(d2, 0) / (2 * sigma ** 2))
    n, m = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return 1000 * ((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                   - 2 * kxy.mean())


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kontrol", action="store_true", help="only the metric checks S1/S2 -> v2/olcumler/kontrol.json")
    cli = p.parse_args()
    os.chdir(ROOT)
    log = v2_log()
    os.makedirs(V2_MEASURES, exist_ok=True)
    from transformers import ClapModel, ClapProcessor
    from audiobox_aesthetics.infer import initialize_predictor
    clap = ClapModel.from_pretrained(CLAP).to("cuda").eval()
    processor = ClapProcessor.from_pretrained(CLAP)
    aes = initialize_predictor()
    cache_path = os.path.join(V2_MEASURES, "gomme.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}

    @torch.no_grad()
    def emb(key, make):
        if key not in cache:
            inputs = processor(audio=make(), sampling_rate=CLAP_RATE, return_tensors="pt").to("cuda")
            out = clap.get_audio_features(**inputs)
            out = getattr(out, "pooler_output", out)
            cache[key] = torch.nn.functional.normalize(out, dim=-1).cpu().numpy()
        return cache[key]

    def pq(paths):
        values = []
        for i in range(0, len(paths), 8):
            batch = []
            for path in paths[i:i + 8]:
                wav, sr = sf.read(path, dtype="float32", always_2d=True)
                batch.append({"path": torch.from_numpy(wav.T.copy()), "sample_rate": sr})
            values += [row["PQ"] for row in aes.forward(batch)]
        return values

    pilot = load_prompts()
    ranking = load_prompts(V2_RANK_PROMPTS)
    excluded = {p["track_id"] for p in pilot} | {p["track_id"] for p in ranking}
    val = [r for r in load_split("data/manifests/tracks.csv", "validation") if not r.get("exclude_reason")]
    val_w = {}
    for r in val:
        total = librosa.get_duration(path=r["path"])
        val_w[r["track_id"]] = emb(f"val/{r['track_id']}", lambda: windows(r["path"], max(0.0, (total - 20) / 2), 20.0))
    ref = np.concatenate([w for t, w in val_w.items() if t not in excluded])
    d2 = (ref * ref).sum(1)[:, None] + (ref * ref).sum(1)[None, :] - 2 * ref @ ref.T
    sigma = float(np.median(np.sqrt(np.maximum(d2[np.triu_indices(len(ref), 1)], 0))))
    with open(LORA_CSV, encoding="utf-8") as f:
        train_w = np.concatenate([emb(f"lora/{r['track_id']}", lambda: windows(os.path.join(LORA_DATA, f"{r['track_id']}.flac")))
                                  for r in csv.DictReader(f)])
    threshold = float(np.percentile([float((w @ train_w.T).max()) for w in val_w.values()], 99))
    np.savez(cache_path, **cache)
    log(f"v2_olc: reference {len(ref)} windows from {sum(t not in excluded for t in val_w)} validation tracks, "
        f"sigma {sigma:.4f}, E1 threshold {threshold:.4f}")

    rows = []

    def measure(group, name, folder, items):
        paths = [os.path.join(folder, f"{it['clip']}.wav") for it in items]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"{group}/{name}: {len(missing)} clips missing, e.g. {missing[0]}")
        w = [emb(f"{group}/{name}/{it['clip']}", lambda p=p: windows(p)) for it, p in zip(items, paths)]
        q = pq(paths)
        nn = [float((x @ train_w.T).max()) for x in w]
        for it, value, near in zip(items, q, nn):
            rows.append({"group": group, "condition": name, "clip": it["clip"], "style": it["style"], "PQ": value,
                         "lora_train_max_cos": near})
        result = {"clips": len(items), "PQ": float(np.mean(q)), "KAD": float(kad(np.concatenate(w), ref, sigma)),
                  "E1_over": int(sum(v > threshold for v in nn))}
        result["E1_fail"] = result["E1_over"] > E1_SHARE * len(items)
        log(f"v2_olc: {group}/{name} PQ {result['PQ']:.3f} KAD {result['KAD']:.3f} E1 {result['E1_over']}/{len(items)}")
        return result

    # S1/S2 on clips the listener already rated
    pilot_res = {c: measure("pilot", c, os.path.join(CLIPS, c), pilot) for c in ("gercek", "sifirdan", "ace_sifir", "ace_lora")}
    tani = [p for p in pilot if p["clip"].endswith("_01")]
    tani_res = {c: measure("tani", c, os.path.join(CLIPS, c), tani) for c in ("tani_yarim", "tani_ep20")}
    s1 = pilot_res["ace_sifir"]["PQ"] > pilot_res["ace_lora"]["PQ"] and tani_res["tani_yarim"]["PQ"] > tani_res["tani_ep20"]["PQ"]
    s2 = pilot_res["ace_sifir"]["KAD"] < pilot_res["sifirdan"]["KAD"] and pilot_res["ace_sifir"]["KAD"] < pilot_res["ace_lora"]["KAD"]
    key = json.load(open(os.path.join(LISTEN, "cevap_anahtari.json"), encoding="utf-8"))
    with open(os.path.join(LISTEN, "puanlar_zeynep.csv"), encoding="utf-8-sig") as f:
        rated = {r["id"]: int(r["kalite"]) for r in csv.DictReader(f) if r["kalite"]}
    pq_of = {(r["condition"], r["clip"]): r["PQ"] for r in rows if r["group"] == "pilot"}
    pairs = [(pq_of[(key[i]["condition"], key[i]["clip"])], v) for i, v in rated.items()]
    rho, p_rho = spearmanr(*zip(*pairs))
    log(f"v2_olc: S1 (PQ agrees with the ears) {s1}; S2 (KAD agrees) {s2}; "
        f"Spearman PQ vs kalite rho {rho:.3f} p {p_rho:.4f} (n = {len(pairs)}, reported only)")
    np.savez(cache_path, **cache)
    if cli.kontrol:
        with open(os.path.join(V2_MEASURES, "kontrol.json"), "w", encoding="utf-8") as f:
            json.dump({"S1": s1, "S2": s2, "spearman_pq_kalite": {"rho": float(rho), "p": float(p_rho), "n": len(pairs)},
                       "pilot": pilot_res, "tani": tani_res}, f, indent=2)
        return

    with open(os.path.join(V2_CANDIDATES, "adaylar.json"), encoding="utf-8") as f:
        plan = json.load(f)
    cand = {}
    for c in plan["candidates"]:
        cand[c["name"]] = {**c, **measure("aday", c["name"], os.path.join(V2_CANDIDATES, c["name"]), ranking)}
    np.savez(cache_path, **cache)
    base = cand.pop("ace_sifir")

    eligible = [c for c in cand.values() if not c["E1_fail"] and (not s1 or c["PQ"] >= base["PQ"] - PQ_MARGIN)]
    if not s1 and not s2:
        names = [f"ep{plan['b']:03d}_g050", f"ep{plan['b']:03d}_g100"]
        chosen, rule = [cand[n] for n in names if n in cand], "S1 and S2 failed: b at 0.5 and 1.0"
    elif not eligible:
        chosen, rule = [], "v2 bozulma: no eligible candidate"
    elif s2 and not any(c["KAD"] < base["KAD"] for c in eligible):
        chosen, rule = [], "LoRA v2 verimize olculebilir bir yakinlasma saglamadi (no eligible candidate below ace_sifir KAD)"
    elif s2:
        chosen, rule = sorted(eligible, key=lambda c: c["KAD"])[:2], "eligible candidates by KAD (ascending)"
    else:
        chosen, rule = sorted(eligible, key=lambda c: -c["PQ"])[:2], "S2 failed: eligible candidates by PQ (descending)"
    summary = {"reference_windows": len(ref), "sigma": sigma, "E1_threshold": threshold, "S1": s1, "S2": s2,
               "spearman_pq_kalite": {"rho": float(rho), "p": float(p_rho), "n": len(pairs)},
               "pilot": pilot_res, "tani": tani_res, "ace_sifir": base, "candidates": list(cand.values()),
               "eligible": [c["name"] for c in eligible], "rule": rule,
               "chosen": [{"name": c["name"], "epoch": c["epoch"], "scale": c["scale"]} for c in chosen]}
    with open(os.path.join(V2_MEASURES, "siralama.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(V2_MEASURES, "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"v2_olc: {rule}; chosen {[c['name'] for c in chosen]}")


if __name__ == "__main__":
    main()
