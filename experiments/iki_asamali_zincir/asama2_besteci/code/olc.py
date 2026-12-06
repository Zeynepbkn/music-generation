"""asama2_besteci §6: objective measures (reported, never part of the decision). asama1_seslestirici/kod/olc.py
unchanged except the sources: the same models and definitions (FAD official LAION-CLAP music, KAD HF larger_clap_music
x 1000, CLAP style score / accuracy, KL-PaSST with the style mean of all real clips, Audiobox PQ/PC/CE/CU, E1).
Sources: referans (asama1 kesitler/olcum/referans, 180 clips, unchanged), gercek and seslestirici (asama1, the 99
measurement tracks; seslestirici = the chain's upper bound with the real notes), zincir (kesitler/olcum/zincir, 99),
hibrit_v2 and sifirdan (hibrit_v2_repa/kesitler/olcum, 100 each, reused).
Writes olcumler/{olcum.json, kesit_olcumleri.csv, olcum_tablosu.md}; --tablo only rewrites the table. ACE environment:
    tools/acestep_env/Scripts/python experiments/iki_asamali_zincir/asama2_besteci/kod/olc.py"""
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
from ortak2 import MEASURE_CLIPS2, MEASURES2  # noqa: E402  (sets ASAMA1_LOG to asama2_besteci/uretim.log)
from ortak import (CUT, EXP, MEASURE_CLIPS, MEASURES, PILOT, ROOT, V2, Log, listening_groups, measure_tracks,  # noqa: E402,F401
                   validation_rows)

CLAP, CLAP_RATE, WIN, PASST_RATE = "laion/larger_clap_music", 48000, 10.0, 32000
STYLE_TEXT = {"ambient": "ambient", "chillout": "chillout", "classical": "classical", "easylistening": "easy listening",
              "electronic": "electronic", "jazz": "jazz", "lofi": "lofi hip hop", "newage": "new age",
              "other": "instrumental", "soundtrack": "soundtrack"}
ORDER = ("referans", "gercek", "seslestirici", "zincir", "hibrit_v2", "sifirdan")


def reference(styles, log):
    out = os.path.join(MEASURE_CLIPS, "referans")
    os.makedirs(out, exist_ok=True)
    skip = {g["track_id"] for g in listening_groups(styles)} | {m["track_id"] for m in measure_tracks(styles)}
    rows = [r for r in validation_rows() if r["track_id"] not in skip]
    seconds = CUT[1] - CUT[0]
    for r in rows:
        path = os.path.join(out, f"{r['track_id']}.wav")
        if not os.path.exists(path):
            total = librosa.get_duration(path=r["path"])
            y, _ = librosa.load(r["path"], sr=CLAP_RATE, mono=True, offset=max(0.0, (total - seconds) / 2),
                                duration=seconds)
            sf.write(path, y, CLAP_RATE, subtype="PCM_16")
    log(f"olc: referans {len(rows)} validation clips (listening and measurement tracks left out)")
    return [(os.path.join(out, f"{r['track_id']}.wav"), r["style"]) for r in rows]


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


def sources(styles, clip_root, log):
    style_of = {m["name"]: m["style"] for m in measure_tracks(styles)}
    clips = {"referans": reference(styles, log)}
    for system, root in (("gercek", MEASURE_CLIPS), ("seslestirici", MEASURE_CLIPS), ("zincir", clip_root)):
        files = sorted(glob.glob(os.path.join(root, system, "*.wav")))
        clips[system] = [(f, style_of[os.path.basename(f)[:-4]]) for f in files]
    for system in ("hibrit_v2", "sifirdan"):
        files = sorted(glob.glob(os.path.join(V2, "kesitler", "olcum", system, "*.wav")))
        clips[system] = [(f, os.path.basename(f).rsplit("_", 1)[0]) for f in files]
    for system, items in clips.items():
        if not items:
            raise SystemExit(f"olc: no clips for {system}")
    return clips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=MEASURE_CLIPS2, help="code test only: another clip root")
    p.add_argument("--cikti", default=MEASURES2, help="code test only: another output folder")
    p.add_argument("--limit", type=int, help="code test only: first N clips per source")
    p.add_argument("--tablo", action="store_true", help="only rewrite olcum_tablosu.md")
    args = p.parse_args()
    os.chdir(ROOT)
    if args.tablo:
        table(args.cikti)
        return
    log = Log()
    import laion_clap
    import yaml
    from audiobox_aesthetics.infer import initialize_predictor
    from hear21passt.base import get_basic_model
    from huggingface_hub import hf_hub_download
    from transformers import ClapModel, ClapProcessor
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        styles = yaml.safe_load(f)["styles"]
    clips = {k: v[:args.limit] for k, v in sources(styles, args.kesitler, log).items()}
    os.makedirs(args.cikti, exist_ok=True)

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

    ref_w = np.concatenate(emb["referans"])
    d2 = (ref_w * ref_w).sum(1)[:, None] + (ref_w * ref_w).sum(1)[None, :] - 2 * ref_w @ ref_w.T
    sigma = float(np.median(np.sqrt(np.maximum(d2[np.triu_indices(len(ref_w), 1)], 0))))
    # KL target = style mean of ALL real clips (referans + gercek): newage has no referans track left (on_kayit §6);
    # a real clip is compared with the mean of the other real clips of its style (leave one out).
    real_probs = np.concatenate([probs["referans"], probs["gercek"]])
    real_styles = np.array([s for _, s in clips["referans"]] + [s for _, s in clips["gercek"]])
    offset = {"referans": 0, "gercek": len(clips["referans"])}
    style_mean = {s: real_probs[real_styles == s].mean(0) for s in styles if (real_styles == s).any()}

    def kl(p_, q_):
        p_, q_ = np.clip(p_, 1e-10, 1), np.clip(q_, 1e-10, 1)
        return float((p_ * np.log(p_ / q_)).sum())

    for system, rows in per_clip.items():
        for i, row in enumerate(rows):
            if system in offset:
                others = [j for j in np.where(real_styles == row["style"])[0] if j != offset[system] + i]
                target = real_probs[others].mean(0) if others else style_mean[row["style"]]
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

    half_a, half_b = np.concatenate(emb["referans"][0::2]), np.concatenate(emb["referans"][1::2])
    lref = np.concatenate(lemb["referans"])
    lhalf_a, lhalf_b = np.concatenate(lemb["referans"][0::2]), np.concatenate(lemb["referans"][1::2])
    result = {"sigma": sigma, "E1_threshold": threshold, "reference_clips": len(clips["referans"]), "systems": {}}
    for system, rows in per_clip.items():
        if system == "referans":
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
        writer = csv.DictWriter(f, list(per_clip["referans"][0]))
        writer.writeheader()
        for rows in per_clip.values():
            writer.writerows(rows)
    table(args.cikti)


def table(folder):
    with open(os.path.join(folder, "olcum.json"), encoding="utf-8") as f:
        res = json.load(f)["systems"]
    cols = [("FAD_CLAP", "FAD-CLAP ↓", 3), ("KAD_CLAP", "KAD ↓", 1), ("CLAP_stil", "CLAP stil ↑", 3),
            ("CLAP_stil_dogruluk", "Stil doğruluk ↑", 2), ("KL_PaSST", "KL-PaSST ↓", 2), ("PQ", "PQ ↑", 2),
            ("PC", "PC", 2), ("CE", "CE ↑", 2), ("CU", "CU ↑", 2), ("E1_over", "E1", 0), ("clips", "Kesit", 0)]
    lines = ["| Kaynak | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for s in ORDER:
        if s in res:
            lines.append(f"| {s} | " + " | ".join(f"{res[s][k]:.{d}f}" for k, _, d in cols) + " |")
    text = ("# Ölçüm tablosu (karara girmez)\n\nreferans satırı: referansın iki yarısı birbirine karşı (taban). "
            "gercek: 99 ölçüm parçasının aslı; seslestirici: aynı parçaların gerçek notalarıyla (zincirin üst sınırı); zincir: besteci → sesleştirici, aynı stil ve tohumlarla.\n\n" + "\n".join(lines) + "\n")
    path = os.path.join(folder, "_yok_nota_takibi.json")  # stage 2: no note following (no given notes)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            follow = json.load(f)["systems"]
        text += "\n## Nota takibi (Basic Pitch, verilen notalara karşı; 25 kare/sn, kesilen 20 sn)\n\n"
        text += "| Kaynak | Kare F1 (eşik 0,3) ↑ | Kroma korelasyonu ↑ | Kesit |\n|---|---|---|---|\n"
        for s in ("gercek", "vae_tavan", "seslestirici"):
            if s in follow:
                text += f"| {s} | {follow[s]['f1']:.3f} | {follow[s]['kroma_r']:.3f} | {follow[s]['clips']} |\n"
    path = os.path.join(folder, "melodi.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            melody = json.load(f)["systems"]
        keys = [k for k in melody["referans"] if not k.startswith("_")]
        text += "\n## Melodi ölçüleri (Basic Pitch); parantezde referansa mutlak uzaklık\n\n| Kaynak | " + \
                " | ".join(keys) + " |\n" + "|---" * (len(keys) + 1) + "|\n"
        for s in ORDER:
            if s in melody:
                text += f"| {s} | " + " | ".join(
                    f"{melody[s][k]:.3f} ({abs(melody[s][k] - melody['referans'][k]):.3f})" for k in keys) + " |\n"
    path = os.path.join(folder, "rulo.json")
    if os.path.exists(path):  # asama2: rulo_olc.py
        with open(path, encoding="utf-8") as f:
            rulo = json.load(f)
        keys = [k for k in rulo["systems"]["referans"] if k not in ("rolls", "E1_rulo_over")]
        text += ("\n## Nota rulosu ölçüleri (kesilen 20 sn; aktif = > 0,3); parantezde referansa mutlak uzaklık\n\n"
                 f"E1_rulo eşiği (gerçek validation rulolarının 99. yüzdeliği): {rulo['E1_rulo_threshold']:.3f}, "
                 f"{rulo['E1_rulo_windows']} train penceresi.\n\n| Kaynak | " + " | ".join(keys) +
                 " | E1_rulo | Rulo |\n" + "|---" * (len(keys) + 3) + "|\n")
        ref = rulo["systems"]["referans"]
        for s_, v in rulo["systems"].items():
            text += (f"| {s_} | " + " | ".join(f"{v[k]:.3f} ({abs(v[k] - ref[k]):.3f})" for k in keys)
                     + f" | {v['E1_rulo_over']} | {v['rolls']} |\n")
    with open(os.path.join(folder, "olcum_tablosu.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
