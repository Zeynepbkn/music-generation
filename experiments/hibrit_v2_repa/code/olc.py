"""hibrit_v2_repa §4: objective measures of the 100-clip measurement set and the E1 safety check.

Systems: kesitler/olcum/<system>/*.wav (ortak.SYSTEMS) and gercek = the middle 20 s of every validation track outside
the listening groups (written once to kesitler/olcum/gercek/<track_id>.wav, 48 kHz mono, for melodi_olc.py too).
- KAD and E1: HF CLAP (laion/larger_clap_music, 10 s windows), as hibrit v1 (KAD: unbiased MMD, median-distance
  bandwidth). Its text tower gives near-identical vectors for every text with transformers 4.57 (text-text cosine
  0.999, checked 1 Dec 2026), so it is not used for text.
- FAD and style: the official LAION-CLAP music checkpoint (laion_clap, HTSAT-base,
  music_audioset_epoch_15_esc_90.14.pt; the ATTM 2026 FAD model), 10 s windows: FAD against gercek; style score =
  cosine of the clip (mean window embedding) to "<style text> music", zero-shot style accuracy over the 10 texts.
- gercek's own FAD/KAD row = half A vs half B of the reference (the floor).
- KL-PaSST: AudioSet softmax of the clip (mean over its 10 s windows, 32 kHz), KL(mean of gercek clips of the style
  || clip); for gercek, each clip against its style mean without itself.
- Audiobox Aesthetics: PQ, PC, CE, CU.
- E1 (hibrit v1/v2 definition): highest CLAP window cosine to the train windows (middle 60 s of all train tracks,
  hazir_model_pilotu/v3/olcumler/gomme.npz, read only); threshold = 99th percentile of the same value over the
  validation tracks. hibrit_v2 with more than 20 of 100 clips over it -> no listening (§4).
Reads olcumler/melodi.json (melodi_olc.py) if present for the table. Writes olcumler/{olcum.json, kesit_olcumleri.csv,
kontrol.json, olcum_tablosu.md}. ACE environment, project root:
    tools/acestep_env/Scripts/python experiments/hibrit_v2_repa/kod/olc.py"""
import argparse
import csv
import glob
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy import linalg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CUT, EXP, MANIFEST, MEASURE_CLIPS, MEASURES, PILOT, ROOT, SYSTEMS, Log, listening_groups  # noqa: E402

CLAP, CLAP_RATE, WIN = "laion/larger_clap_music", 48000, 10.0
PASST_RATE = 32000
E1_LIMIT = 20
STYLE_TEXT = {"ambient": "ambient", "chillout": "chillout", "classical": "classical", "easylistening": "easy listening",
              "electronic": "electronic", "jazz": "jazz", "lofi": "lofi hip hop", "newage": "new age",
              "other": "instrumental", "soundtrack": "soundtrack"}


def reference(styles, log):
    """gercek clips: middle 20 s of the validation tracks outside the listening groups -> {name: style}."""
    out = os.path.join(MEASURE_CLIPS, "gercek")
    os.makedirs(out, exist_ok=True)
    skip = {g["track_id"] for g in listening_groups(styles)}
    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "validation" and not r["exclude_reason"]
                and r["track_id"] not in skip]
    seconds = CUT[1] - CUT[0]
    for r in rows:
        path = os.path.join(out, f"{r['track_id']}.wav")
        if not os.path.exists(path):
            total = librosa.get_duration(path=r["path"])
            y, _ = librosa.load(r["path"], sr=CLAP_RATE, mono=True, offset=max(0.0, (total - seconds) / 2),
                                duration=seconds)
            sf.write(path, y, CLAP_RATE, subtype="PCM_16")
    log(f"olc: gercek {len(rows)} validation clips (listening tracks left out)")
    return {r["track_id"]: r["style"] for r in rows}


def windows(y, rate):
    step = int(WIN * rate)
    return [y[i:i + step] for i in range(0, len(y) - step + 1, step)] or [np.pad(y, (0, step - len(y)))]


def frechet(x, y):
    mu1, mu2 = x.mean(0), y.mean(0)
    s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean.real))


def kad(x, y, sigma):
    def k(a, b):
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return np.exp(-np.maximum(d2, 0) / (2 * sigma ** 2))
    n, m = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return float(1000 * ((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                         - 2 * kxy.mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=MEASURE_CLIPS, help="code test only: another clip root")
    p.add_argument("--cikti", default=MEASURES, help="code test only: another output folder")
    p.add_argument("--tablo", action="store_true", help="only rewrite olcum_tablosu.md (after melodi_olc.py)")
    args = p.parse_args()
    os.chdir(ROOT)
    if args.tablo:
        table(args.cikti)
        return
    log = Log()
    import yaml
    from audiobox_aesthetics.infer import initialize_predictor
    from hear21passt.base import get_basic_model
    from transformers import ClapModel, ClapProcessor
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        styles = yaml.safe_load(f)["styles"]
    ref_style = reference(styles, log)
    os.makedirs(args.cikti, exist_ok=True)

    clips = {"gercek": [(os.path.join(MEASURE_CLIPS, "gercek", f"{t}.wav"), s) for t, s in sorted(ref_style.items())]}
    for system in SYSTEMS:
        files = sorted(glob.glob(os.path.join(args.kesitler, system, "*.wav")))
        if not files:
            raise SystemExit(f"olc: no clips in {os.path.join(args.kesitler, system)}")
        clips[system] = [(f, os.path.basename(f).rsplit("_", 1)[0]) for f in files]

    import laion_clap
    from huggingface_hub import hf_hub_download
    clap = ClapModel.from_pretrained(CLAP).to("cuda").eval()
    processor = ClapProcessor.from_pretrained(CLAP)
    lclap = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
    lclap.load_ckpt(hf_hub_download("lukewys/laion_clap", "music_audioset_epoch_15_esc_90.14.pt"), verbose=False)
    lclap.eval()
    passt = get_basic_model(mode="logits").to("cuda").eval()
    aes = initialize_predictor()
    with torch.no_grad():
        text = lclap.get_text_embedding([f"{STYLE_TEXT[s]} music" for s in styles], use_tensor=False)
    text = text / np.linalg.norm(text, axis=1, keepdims=True)

    per_clip, emb, lemb, probs = {}, {}, {}, {}
    for system, items in clips.items():
        rows, w_all, l_all, p_all = [], [], [], []
        for i in range(0, len(items), 8):
            batch = items[i:i + 8]
            audio = [librosa.load(f, sr=CLAP_RATE, mono=True)[0] for f, _ in batch]
            q = aes.forward([{"path": torch.from_numpy(y[None].copy()), "sample_rate": CLAP_RATE} for y in audio])
            for (f, style), y, a in zip(batch, audio, q):
                with torch.no_grad():
                    inputs = processor(audio=windows(y, CLAP_RATE), sampling_rate=CLAP_RATE, return_tensors="pt").to("cuda")
                    e = clap.get_audio_features(**inputs)
                    e = torch.nn.functional.normalize(getattr(e, "pooler_output", e), dim=-1).cpu().numpy()
                    y32 = librosa.resample(y, orig_sr=CLAP_RATE, target_sr=PASST_RATE)
                    logits = passt(torch.from_numpy(np.stack(windows(y32, PASST_RATE))).float().cuda())
                    pr = torch.softmax(logits.float(), -1).mean(0).cpu().numpy()
                    le = lclap.get_audio_embedding_from_data(x=np.stack(windows(y, CLAP_RATE)).astype(np.float32),
                                                             use_tensor=False)
                le = le / np.linalg.norm(le, axis=1, keepdims=True)
                c = le.mean(0) / np.linalg.norm(le.mean(0))
                sims = text @ c
                w_all.append(e)
                l_all.append(le)
                p_all.append(pr)
                rows.append({"system": system, "clip": os.path.basename(f), "style": style,
                             "clap_style": float(sims[styles.index(style)]),
                             "clap_style_correct": int(np.argmax(sims) == styles.index(style)),
                             **{k: float(a[k]) for k in ("PQ", "PC", "CE", "CU")}})
        per_clip[system], emb[system], lemb[system], probs[system] = rows, w_all, l_all, np.stack(p_all)
        log(f"olc: {system}: {len(rows)} clips embedded")

    ref_w = np.concatenate(emb["gercek"])
    d2 = (ref_w * ref_w).sum(1)[:, None] + (ref_w * ref_w).sum(1)[None, :] - 2 * ref_w @ ref_w.T
    sigma = float(np.median(np.sqrt(np.maximum(d2[np.triu_indices(len(ref_w), 1)], 0))))
    ref_styles = np.array([s for _, s in clips["gercek"]])
    style_mean = {s: probs["gercek"][ref_styles == s].mean(0) for s in styles}

    def kl(p, q):
        p, q = np.clip(p, 1e-10, 1), np.clip(q, 1e-10, 1)
        return float((p * np.log(p / q)).sum())

    for system, rows in per_clip.items():
        for i, row in enumerate(rows):
            if system == "gercek":
                same = np.where(ref_styles == row["style"])[0]
                others = [j for j in same if j != i]
                target = probs["gercek"][others].mean(0) if others else style_mean[row["style"]]
            else:
                target = style_mean[row["style"]]
            row["kl_passt"] = kl(target, probs[system][i])

    shared = np.load(os.path.join(PILOT, "v3", "olcumler", "gomme.npz"))
    train_w = np.concatenate([shared[k] for k in shared.files if k.startswith("train/")])
    val = {k[4:]: shared[k] for k in shared.files if k.startswith("val/")}
    threshold = float(np.percentile([float((w @ train_w.T).max()) for w in val.values()], 99))
    for system, rows in per_clip.items():
        for row, e in zip(rows, emb[system]):
            row["train_max_cos"] = float((e @ train_w.T).max())
            row["over_E1"] = int(row["train_max_cos"] > threshold)

    half_a, half_b = np.concatenate(emb["gercek"][0::2]), np.concatenate(emb["gercek"][1::2])
    lref = np.concatenate(lemb["gercek"])
    lhalf_a, lhalf_b = np.concatenate(lemb["gercek"][0::2]), np.concatenate(lemb["gercek"][1::2])
    result = {"sigma": sigma, "E1_threshold": threshold, "reference_clips": len(clips["gercek"]), "systems": {}}
    for system, rows in per_clip.items():
        if system == "gercek":
            fad, kd = frechet(lhalf_a, lhalf_b), kad(half_a, half_b, sigma)
        else:
            fad, kd = frechet(np.concatenate(lemb[system]), lref), kad(np.concatenate(emb[system]), ref_w, sigma)
        result["systems"][system] = {
            "clips": len(rows), "FAD_CLAP": fad, "KAD_CLAP": kd,
            "CLAP_stil": float(np.mean([r["clap_style"] for r in rows])),
            "CLAP_stil_dogruluk": float(np.mean([r["clap_style_correct"] for r in rows])),
            "KL_PaSST": float(np.mean([r["kl_passt"] for r in rows])),
            **{k: float(np.mean([r[k] for r in rows])) for k in ("PQ", "PC", "CE", "CU")},
            "E1_over": int(sum(r["over_E1"] for r in rows))}
        s = result["systems"][system]
        log(f"olc: {system}: FAD {s['FAD_CLAP']:.3f} KAD {s['KAD_CLAP']:.2f} CLAP-stil {s['CLAP_stil']:.3f} "
            f"({s['CLAP_stil_dogruluk']:.2f}) KL {s['KL_PaSST']:.3f} PQ {s['PQ']:.2f} E1 {s['E1_over']}/{len(rows)}")
    with open(os.path.join(args.cikti, "olcum.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.cikti, "kesit_olcumleri.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(per_clip["gercek"][0]))
        writer.writeheader()
        for rows in per_clip.values():
            writer.writerows(rows)
    over = result["systems"]["hibrit_v2"]["E1_over"]
    check = {"E1_over": over, "E1_limit": E1_LIMIT, "listening": over <= E1_LIMIT,
             "decision": "ezberleme: no listening" if over > E1_LIMIT else "E1 passed: listening"}
    if args.cikti == MEASURES:
        with open(os.path.join(args.cikti, "kontrol.json"), "w", encoding="utf-8") as f:
            json.dump(check, f, indent=2)
    log(f"olc: E1 hibrit_v2 {over}/100 (limit > {E1_LIMIT}) -> {check['decision']}")
    table(args.cikti)


def table(folder):
    """olcum_tablosu.md from olcum.json (+ melodi.json when present)."""
    with open(os.path.join(folder, "olcum.json"), encoding="utf-8") as f:
        res = json.load(f)["systems"]
    melody = {}
    if os.path.exists(os.path.join(folder, "melodi.json")):
        with open(os.path.join(folder, "melodi.json"), encoding="utf-8") as f:
            melody = json.load(f)["systems"]
    order = ["gercek", *SYSTEMS]
    cols = [("FAD_CLAP", "FAD-CLAP ↓", 3), ("KAD_CLAP", "KAD ↓", 1), ("CLAP_stil", "CLAP stil ↑", 3),
            ("CLAP_stil_dogruluk", "Stil doğruluk ↑", 2), ("KL_PaSST", "KL-PaSST ↓", 2), ("PQ", "PQ ↑", 2),
            ("PC", "PC", 2), ("CE", "CE ↑", 2), ("CU", "CU ↑", 2), ("E1_over", "E1", 0)]
    lines = ["| Kaynak | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for s in order:
        if s in res:
            lines.append(f"| {s} | " + " | ".join(f"{res[s][k]:.{d}f}" for k, _, d in cols) + " |")
    text = "# Ölçüm tablosu (§4, karara girmez)\n\ngercek satırı: referansın iki yarısı birbirine karşı (taban).\n\n"
    text += "\n".join(lines) + "\n"
    if melody:
        keys = [k for k in melody["gercek"] if not k.startswith("_")]
        text += "\n## Melodi ölçüleri (Basic Pitch); parantezde gerçeğe mutlak uzaklık\n\n| Kaynak | " + \
                " | ".join(keys) + " |\n" + "|---" * (len(keys) + 1) + "|\n"
        for s in order:
            if s in melody:
                text += f"| {s} | " + " | ".join(
                    f"{melody[s][k]:.3f} ({abs(melody[s][k] - melody['gercek'][k]):.3f})" for k in keys) + " |\n"
    with open(os.path.join(folder, "olcum_tablosu.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
