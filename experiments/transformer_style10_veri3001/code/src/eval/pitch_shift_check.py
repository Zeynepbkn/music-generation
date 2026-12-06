"""Gate of experiments/transformer_style10_ton_kaydirma (step 0b): is pitch shifting safe for the token chain, and
which tool, librosa or Rubber Band?

Make (default): 2 TRAIN tracks per style (random.Random(seed), tracks sorted by id), the middle --seconds of the
cleaned audio, shifted k = -3 and +3 (--shifts) with both tools. The whole track is shifted at its source
sample rate and then cleaned and cropped like the original (pitch_shift.load_clean_shifts); --after-resample
shifts the 22,050 Hz crop instead, the order of the first two runs. Measures through the VQ-VAE (encode -> decoder), per track:
  shift_corr      chroma of the shifted mel vs the original chroma rolled by k: was the shift right?
  vq_chroma       chroma of the VQ-VAE reconstruction vs its input mel (also for the unshifted original)
  vq_l1_db        L1 in dB between the reconstruction and its input mel (also for the unshifted original)
Listening: 6 of those tracks (the lofi and electronic ones first), groups (track, k) of three clips through the flow
renderer (seed 0) and Vocos, blind X/Y/Z: original, librosa, rubberband. Rated 1-5 for naturalness.
Writes olcumler/, kesitler/ (with ham/: the shifted audio itself, outside the token chain), dinleme/sayfa and the key.

--analyse: dinleme/puanlar.csv + olcumler/ -> on_kontrol_sonuc.json with the tool choice and the gate.
Run the page: python src/eval/listening_server.py --page <out>/dinleme/sayfa --out <out>/dinleme/puanlar.csv
"""
import argparse
import collections
import csv
import json
import os
import random
import sys
import time

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.export_tokens import encode_track  # noqa: E402
from src.data.mel_dataset import load_split  # noqa: E402
from src.data.pitch_shift import TOOLS, load_clean_shifts, shift  # noqa: E402
from src.data.preprocess import load_clean, log_mel  # noqa: E402
from src.eval.coarse_level_test import PAGE  # noqa: E402
from src.eval.vocoder_comparison import loudness_match  # noqa: E402
from src.eval.vqvae_diagnostics import chroma  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402

EXP = "experiments/transformer_style10_ton_kaydirma/on_kontrol"
RENDERER = "experiments/renderer_flow_main/checkpoints/best.pt"
SHIFTS = (-3, 3)  # default; the gate falls back to (-2, 2) with --shifts -2 2
LISTEN_FIRST = ("lofi", "electronic")
SR = 22050
TOP_BAND_HZ = 9000  # top_band_db: mean mel level above this, to see a band emptied by shifting down

# Thresholds, as written in the experiment README (step 0b) before any result was seen.
MIN_SHIFT_CORR = 0.8        # the shift moves the notes by k
MAX_VQ_CHROMA_DROP = 0.03   # the VQ-VAE keeps the notes of shifted audio about as well as of the original
MAX_VQ_L1_RISE = 0.3        # dB
MIN_EAR_GAIN = 0.5          # rubberband over librosa, mean naturalness
MAX_EAR_LOSS = 1.0          # chosen tool vs original, mean naturalness

TEXT = {
    "<title>Melodi Testi</title>": "<title>Ton Kaydırma Kontrolü</title>",
    "<h1>Melodi Testi</h1>": "<h1>Ton Kaydırma Kontrolü</h1>",
    'q.append("Melodi: ")': 'q.append("Doğallık: ")',
    '"coarse-level-test"': '"ton-kaydirma-on-kontrol"',
}
INTRO = ("<p class=\"meta\">Her grupta aynı parçadan üç kesit var (X, Y, Z); sıraları her grupta rastgele. Her birini ayrı "
         "ayrı puanla: <b>ses ne kadar doğal?</b> 1 = belirgin metalik/fazlı ses ya da yumuşamış, yayılmış davul "
         "vuruşları, 3 = hafif yapaylık, 5 = tamamen doğal. Melodiye değil, tınıya ve vuruşlara odaklan. Kesitler "
         "token zincirinden (renderer + Vocos) geçtiği için hepsinde biraz bulanıklık olabilir; kesitleri birbirleriyle "
         "karşılaştır. Cevaplar otomatik olarak proje klasörüne kaydedilir.</p>")


def pick(manifest, per_style, seed):
    by_style = collections.defaultdict(list)
    for r in sorted(load_split(manifest, "train"), key=lambda r: r["track_id"]):
        by_style[r["style"]].append(r)
    rng = random.Random(seed)
    return [r for s in sorted(by_style) for r in rng.sample(by_style[s], per_style)]


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def make(args):
    os.makedirs(args.out_dir, exist_ok=True)
    log = open(os.path.join(args.out_dir, "uretim.log"), "w", encoding="utf-8")

    def say(text):
        print(text, flush=True)
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        log.flush()

    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    device = torch.device("cuda")
    renderer = TokenRenderer(RENDERER, device)
    vocos = VocosVocoder(device=device)
    mean, std = renderer.mean, renderer.std
    window = renderer.window * renderer.stride
    samples = int(args.seconds * SR)

    tracks = pick("data/manifests/tracks.csv", args.per_style, args.seed)
    listen_rng = random.Random(args.seed + 1)
    first = [next(r for r in tracks if r["style"] == s) for s in LISTEN_FIRST]
    rest = [r for r in tracks if r["style"] not in LISTEN_FIRST]
    seen, others = set(), []
    for r in listen_rng.sample(rest, len(rest)):
        if r["style"] not in seen:
            seen.add(r["style"])
            others.append(r)
    listen = first + others[:args.listen - len(first)]
    listen_ids = {r["track_id"] for r in listen}
    shifts = tuple(args.shifts)
    say(f"tracks={len(tracks)} listen={len(listen)} seconds={args.seconds} shifts={shifts} tools={TOOLS}")

    def tokens_of(mel):
        return torch.from_numpy(encode_track(renderer.vqvae, (mel - mean) / std, window, 4, 64, device)
                                .astype(np.int64)).to(device)

    def vq_measures(mel):
        tokens = tokens_of(mel)
        rec = renderer.render(tokens, "decoder")
        n = min(rec.shape[1], mel.shape[1])
        return tokens, {"vq_l1_db": float(np.abs(rec[:, :n] - mel[:, :n]).mean()),
                        "vq_chroma": corr(chroma(rec[:, :n], audio), chroma(mel[:, :n], audio))}

    audio_dir, raw_dir = os.path.join(args.out_dir, "kesitler"), os.path.join(args.out_dir, "kesitler", "ham")
    os.makedirs(raw_dir, exist_ok=True)
    top = librosa.mel_frequencies(n_mels=audio["n_mels"], fmin=audio["fmin"], fmax=audio["fmax"]) > TOP_BAND_HZ
    rows, clips = [], {}
    for r in tracks:
        clean, _ = load_clean(r["path"], audio)
        start = max(0, (len(clean) - samples) // 2)
        crop = clean[start:start + samples]
        mel0 = log_mel(crop, audio).astype(np.float16).astype(np.float32)
        c0 = chroma(mel0, audio)
        tokens0, m0 = vq_measures(mel0)
        rows.append({"track_id": r["track_id"], "style": r["style"], "tool": "orijinal", "k": 0, "shift_corr": 1.0,
                     "shift_seconds": 0.0, "top_band_db": float(mel0[top].mean()), **m0})
        if r["track_id"] in listen_ids:
            clips[(r["track_id"], 0, "orijinal")] = tokens0
            sf.write(os.path.join(raw_dir, f"{r['track_id']}_orijinal.wav"), crop, SR, subtype="PCM_16")
        for tool in TOOLS:
            t = time.time()
            if args.after_resample:  # on_kontrol_pm3 and on_kontrol_pm2: shift the 22,050 Hz crop
                copies = {k: shift(crop, SR, k, tool) for k in shifts}
            else:  # shift the whole track at its source rate, then the same cleaning and the same crop
                full, base = load_clean_shifts(r["path"], audio, shifts, tool)
                assert len(base) == len(clean), (r["track_id"], len(base), len(clean))
                copies = {k: y[start:start + samples] for k, y in full.items()}
            took = (time.time() - t) / len(shifts)
            for k, shifted in copies.items():
                mel = log_mel(shifted, audio).astype(np.float16).astype(np.float32)
                tokens, m = vq_measures(mel)
                rows.append({"track_id": r["track_id"], "style": r["style"], "tool": tool, "k": k,
                             "shift_corr": corr(chroma(mel, audio), np.roll(c0, k, axis=0)),
                             "shift_seconds": round(took, 3), "top_band_db": float(mel[top].mean()), **m})
                if r["track_id"] in listen_ids:
                    clips[(r["track_id"], k, tool)] = tokens
                    sf.write(os.path.join(raw_dir, f"{r['track_id']}_{tool}_{k:+d}.wav"),
                             np.clip(shifted, -1, 1), SR, subtype="PCM_16")
        say(f"measured {r['style']} {r['track_id']}")

    os.makedirs(os.path.join(args.out_dir, "olcumler"), exist_ok=True)
    with open(os.path.join(args.out_dir, "olcumler", "parcalar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for (track_id, k, tool), tokens in clips.items():
        wav = vocos(renderer.render(tokens, "renderer", seed=0))
        sf.write(os.path.join(audio_dir, f"{track_id}_{tool}_{k:+d}.wav"), wav, SR, subtype="PCM_16")
    say(f"rendered {len(clips)} clips through renderer + Vocos")

    page_dir = os.path.join(args.out_dir, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    rng = random.Random(args.seed)
    groups = [(r, k) for r in listen for k in shifts]
    rng.shuffle(groups)
    items, key = [], {}
    for n, (r, k) in enumerate(groups, start=1):
        item = f"grup{n:02d}"
        order = ["orijinal", *TOOLS]
        rng.shuffle(order)
        group_clips = []
        for letter, tool in zip("XYZ", order):
            wav, _ = sf.read(os.path.join(audio_dir, f"{r['track_id']}_{tool}_{0 if tool == 'orijinal' else k:+d}.wav"),
                             dtype="float32")
            sf.write(os.path.join(page_dir, "audio", f"{item}_{letter}.wav"), loudness_match(wav, SR), SR, subtype="PCM_16")
            group_clips.append({"letter": letter, "file": f"audio/{item}_{letter}.wav"})
            key[f"{item}_{letter}"] = {"group": item, "track_id": r["track_id"], "style": r["style"], "k": k, "tool": tool}
        items.append({"id": item, "style": r["style"], "clips": group_clips})
    html = PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
    for old, new in TEXT.items():
        assert old in html, old
        html = html.replace(old, new)
    start, end = html.index('<p class="meta">Her grupta'), html.index("</p>", html.index('<p class="meta">Her grupta')) + 4
    html = html[:start] + INTRO + html[end:]
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(args.out_dir, "dinleme", "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2, ensure_ascii=False)
    say(f"listening groups={len(items)} -> {page_dir}")


def analyse(args):
    with open(os.path.join(args.out_dir, "olcumler", "parcalar.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    base = {r["track_id"]: r for r in rows if r["tool"] == "orijinal"}
    shifts = sorted({int(r["k"]) for r in rows if r["tool"] != "orijinal"})
    measures = {}
    for tool in TOOLS:
        per_k = {}
        for k in shifts:
            sel = [r for r in rows if r["tool"] == tool and int(r["k"]) == k]
            per_k[f"{k:+d}"] = {
                "shift_corr": float(np.mean([float(r["shift_corr"]) for r in sel])),
                "vq_chroma_drop": float(np.mean([float(base[r["track_id"]]["vq_chroma"]) - float(r["vq_chroma"]) for r in sel])),
                "vq_l1_rise_db": float(np.mean([float(r["vq_l1_db"]) - float(base[r["track_id"]]["vq_l1_db"]) for r in sel])),
                "shift_seconds_per_30s": float(np.mean([float(r["shift_seconds"]) for r in sel]))}
        measures[tool] = per_k
    reference = {"vq_chroma": float(np.mean([float(r["vq_chroma"]) for r in base.values()])),
                 "vq_l1_db": float(np.mean([float(r["vq_l1_db"]) for r in base.values()]))}

    def passes(tool):
        return all(m["shift_corr"] >= MIN_SHIFT_CORR and m["vq_chroma_drop"] <= MAX_VQ_CHROMA_DROP
                   and m["vq_l1_rise_db"] <= MAX_VQ_L1_RISE for m in measures[tool].values())

    folder = os.path.join(args.out_dir, "dinleme")
    with open(os.path.join(folder, "cevap_anahtari.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(os.path.join(folder, "puanlar.csv"), encoding="utf-8-sig") as f:
        ratings = {r["id"]: int(r["melodi"]) for r in csv.DictReader(f) if r["melodi"]}
    groups = collections.defaultdict(dict)
    for clip, info in key.items():
        if clip in ratings:
            groups[info["group"]][info["tool"]] = ratings[clip]
    complete = [g for g in groups.values() if len(g) == 3]
    score = {t: np.array([g[t] for g in complete]) for t in ("orijinal", *TOOLS)}
    diff = score["rubberband"] - score["librosa"]
    ear = {"groups": len(complete), "mean": {t: float(s.mean()) for t, s in score.items()},
           "rubberband_minus_librosa": {"mean": float(diff.mean()), "higher": int((diff > 0).sum()),
                                        "equal": int((diff == 0).sum()), "lower": int((diff < 0).sum()),
                                        "p": float(wilcoxon(diff).pvalue) if np.any(diff) else 1.0}}

    not_worse = all(measures["rubberband"][k]["shift_corr"] >= measures["librosa"][k]["shift_corr"] - 0.02
                    and measures["rubberband"][k]["vq_chroma_drop"] <= measures["librosa"][k]["vq_chroma_drop"] + 0.02
                    and measures["rubberband"][k]["vq_l1_rise_db"] <= measures["librosa"][k]["vq_l1_rise_db"] + 0.1
                    for k in measures["librosa"])
    tool = "rubberband" if diff.mean() >= MIN_EAR_GAIN and not_worse else "librosa"
    ear_loss = float(score["orijinal"].mean() - score[tool].mean())
    gate = passes(tool) and ear_loss <= MAX_EAR_LOSS
    result = {"reference_unshifted": reference, "measures": measures, "ear": ear,
              "rubberband_not_worse_in_measures": not_worse, "tool": tool,
              "chosen_tool_ear_loss_vs_original": ear_loss, "measures_pass": passes(tool), "gate": gate,
              "decision": f"kapi gecildi: {tool}, kaydirmalar {shifts}" if gate
              else f"kapi gecilmedi ({shifts})"}
    with open(os.path.join(args.out_dir, "on_kontrol_sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-style", type=int, default=2)
    p.add_argument("--listen", type=int, default=6)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shifts", type=int, nargs="+", default=list(SHIFTS))
    p.add_argument("--after-resample", action="store_true",
                   help="old order (on_kontrol_pm3, on_kontrol_pm2): shift the 22,050 Hz crop instead of the source")
    p.add_argument("--out-dir", default=EXP)
    p.add_argument("--analyse", action="store_true")
    args = p.parse_args()
    analyse(args) if args.analyse else make(args)


if __name__ == "__main__":
    main()
