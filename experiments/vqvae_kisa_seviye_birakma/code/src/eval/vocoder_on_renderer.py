"""Does the Vocos vocoder (trained on real mels) still beat Griffin-Lim on the renderer's mels?

For every validation track, a 10 s token-aligned segment from the middle (864 mel frames = 216 token frames):
  real mel      the cached log-mel of the segment (what Vocos was trained on)
  renderer mel  the flow renderer's mel from the track's real VQ-VAE tokens (the kind of mel the Transformer path makes),
                rendered with 54 token frames of context on each side, then cropped to the segment
Both go through Vocos and Griffin-Lim (64 iterations) and are compared with the segment's real 22.05 kHz audio
(preprocess.load_clean): log-STFT distance (the measure that followed the ear in vocos_main) and mel L1 in dB.
The renderer samples its own fine detail, so distances on renderer mels are higher for both vocoders; the question is
which vocoder is closer on the same mel. Also writes a blind A/B page (reference, A, B) on renderer mels.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import collections
import concurrent.futures as cf
import csv
import json
import random
import sys

import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.data.preprocess import load_clean  # noqa: E402
from src.eval.vocoder_comparison import PAGE, griffin_lim, loudness_match  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.vocos import MelFeatures  # noqa: E402
from src.train.train_vocos import stft_distance  # noqa: E402

TOKENS, CONTEXT = 216, 54


def segment_audio(job):
    path, start, length, cfg = job
    clean, _ = load_clean(path, cfg)
    return clean[start:start + length]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocoder", default="experiments/vocos_main/checkpoints/best.pt")
    p.add_argument("--renderer", default="experiments/renderer_flow_main/checkpoints/best.pt")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--token-dir", default="data/cache/tokens/vqvae_rvq4_x4_main")
    p.add_argument("--mel-dir", default="data/cache/mel")
    p.add_argument("--gl-iter", type=int, default=64)
    p.add_argument("--per-style", type=int, default=2, help="listening clips per style")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--out-dir", default="experiments/vocos_main/diagnostics/renderer_mel")
    args = p.parse_args()

    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    sr, hop = audio["sample_rate"], audio["hop_length"]
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    renderer = TokenRenderer(args.renderer, device)
    vocos = VocosVocoder(args.vocoder, device)
    features = MelFeatures(audio).to(device)

    rows = load_split(args.manifest, "validation")
    segs = []
    for r in rows:
        tokens = np.load(os.path.join(args.token_dir, f"{r['track_id']}.npy"))
        t0 = max(CONTEXT, (tokens.shape[1] - TOKENS) // 2)
        lo, hi = t0 - CONTEXT, min(tokens.shape[1], t0 + TOKENS + CONTEXT)
        mel = renderer.render(torch.from_numpy(tokens[:, lo:hi].astype(np.int64)).to(device), "renderer", seed=args.seed)
        f0 = t0 * 4
        frames = TOKENS * 4
        rend = mel[:, (t0 - lo) * 4:(t0 - lo) * 4 + frames].astype(np.float32)
        real = np.load(os.path.join(args.mel_dir, f"{r['track_id']}.npy"))[:, f0:f0 + frames].astype(np.float32)
        segs.append({"row": r, "start": f0 * hop, "real": real, "rend": rend})
    print(f"rendered {len(segs)} segments", flush=True)

    length = (TOKENS * 4 - 1) * hop
    with cf.ProcessPoolExecutor(args.workers) as pool:
        refs = list(pool.map(segment_audio, [(s["row"]["path"], s["start"], length, audio) for s in segs], chunksize=4))
        mels = [m for s in segs for m in (s["real"], s["rend"])]
        gls = list(pool.map(griffin_lim, [(m, audio, args.gl_iter) for m in mels], chunksize=4))
    print("griffin-lim done", flush=True)

    per_clip, outputs = [], []
    with torch.no_grad():
        for i, (s, ref) in enumerate(zip(segs, refs)):
            reference = torch.from_numpy(ref).to(device)[None]
            row = {"track_id": s["row"]["track_id"], "style": s["row"]["style"],
                   "renderer_vs_real_mel_l1_db": float(np.abs(s["rend"] - s["real"]).mean())}
            out = {}
            for mel_name, mel, gl in (("real", s["real"], gls[2 * i]), ("renderer", s["rend"], gls[2 * i + 1])):
                for voc, wav in (("vocos", vocos(mel)), ("griffinlim", gl)):
                    n = min(len(ref), len(wav))
                    fake = torch.from_numpy(np.ascontiguousarray(wav[:n])).to(device)[None]
                    row[f"{mel_name}_{voc}_stft"] = stft_distance(reference[:, :n], fake)
                    row[f"{mel_name}_{voc}_mel_l1_db"] = float((features(fake) - features(reference[:, :n])).abs().mean())
                    out[(mel_name, voc)] = wav[:n]
            per_clip.append(row)
            outputs.append(out)

    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(per_clip[0]))
        writer.writeheader()
        writer.writerows(per_clip)
    summary = {"clips": len(per_clip), "segment_s": round(length / sr, 2), "gl_iter": args.gl_iter,
               "renderer_vs_real_mel_l1_db": float(np.mean([x["renderer_vs_real_mel_l1_db"] for x in per_clip]))}
    for mel_name in ("real", "renderer"):
        for metric in ("stft", "mel_l1_db"):
            v = np.array([x[f"{mel_name}_vocos_{metric}"] for x in per_clip])
            g = np.array([x[f"{mel_name}_griffinlim_{metric}"] for x in per_clip])
            summary[f"{mel_name}_{metric}"] = {"vocos": float(v.mean()), "griffinlim": float(g.mean()),
                                               "vocos_better_share": float((v < g).mean()),
                                               "wilcoxon_p": float(wilcoxon(v, g).pvalue)}
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    rng = random.Random(args.seed)
    page_dir = os.path.join(args.out_dir, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    by_style = collections.defaultdict(list)
    for i, s in enumerate(segs):
        by_style[s["row"]["style"]].append(i)
    items, key = [], {}
    for style in sorted(by_style):
        for n, i in enumerate(rng.sample(by_style[style], min(args.per_style, len(by_style[style]))), 1):
            name = f"{style}_{n:02d}"
            vocos_is_a = rng.random() < 0.5
            v, g = outputs[i][("renderer", "vocos")], outputs[i][("renderer", "griffinlim")]
            a, b = (v, g) if vocos_is_a else (g, v)
            for suffix, sig in (("ref", refs[i]), ("a", a), ("b", b)):
                sf.write(os.path.join(page_dir, "audio", f"{name}_{suffix}.wav"), loudness_match(sig, sr), sr,
                         subtype="PCM_16")
            key[name] = {"track_id": segs[i]["row"]["track_id"], "A": "vocos" if vocos_is_a else "griffinlim",
                         "B": "griffinlim" if vocos_is_a else "vocos"}
            items.append({"id": name, "group": style, "ref": f"audio/{name}_ref.wav", "a": f"audio/{name}_a.wav",
                          "b": f"audio/{name}_b.wav"})
    page = PAGE.replace("vocoder-comparison", "vocoder-renderer").replace(
        "aynı sesin mel\nspektrogramından iki farklı yöntemle geri kurulmuş hali",
        "renderer'ın aynı parçanın token'larından ürettiği mel'in\niki farklı yöntemle sese çevrilmiş hali (ince ayrıntılar renderer'dan geldiği için referanstan biraz farklı olabilir)")
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
    with open(os.path.join(args.out_dir, "dinleme", "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    print(f"listening items={len(items)} -> {page_dir}")


if __name__ == "__main__":
    main()
