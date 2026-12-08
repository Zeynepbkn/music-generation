"""acik_ortuk_karsilastirma §6: objective measures on the test set (reported only; computed after the listening).

Same measures, models and definitions as iki_asamali_zincir/asama1_seslestirici/kod/olc.py, plus FAD-VGGish:
- FAD-VGGish (MusicGen, AudioLDM, MusicLDM, Music ControlNet): frechet_audio_distance package, VGGish embeddings,
  16 kHz, no PCA, no activation layer.
- FAD-CLAP (ATTM 2026, MIDI-REPA): official LAION-CLAP music checkpoint (HTSAT-base,
  music_audioset_epoch_15_esc_90.14.pt), 10 s windows.
- KAD: HF laion/larger_clap_music audio tower, unbiased MMD x 1000, median-distance bandwidth, 10 s windows.
- CLAP style score / zero-shot style accuracy: official LAION-CLAP, "<style text> music".
- KL-PaSST: AudioSet softmax (mean over 10 s windows, 32 kHz), KL(style mean of gercek || clip); a gercek clip
  against the mean of the other gercek clips of its style.
- Audiobox Aesthetics PQ, PC, CE, CU.
- E1: highest CLAP window cosine to the train windows (hazir_model_pilotu/v3/olcumler/gomme.npz) above the 99th
  percentile of the validation tracks (reported only).
Reference set = gercek (the 297 test tracks' kept 20 s); its own FAD/KAD row = half A vs half B (the floor).
Sources: kesitler/olcum/<system>/<track_id>.wav for gercek, vae_tavan, seslestirici, zincir, v2b, v2, sifirdan.
Writes olcumler/{olcum.json, kesit_olcumleri.csv, olcum_tablosu.md}. ACE environment, project root:
    tools/acestep_env/Scripts/python experiments/acik_ortuk_karsilastirma/kod/olc.py"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys

import librosa
import numpy as np
import torch
from scipy import linalg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import EXP, MEASURE_CLIPS, MEASURES, ROOT, Log, measure_jobs  # noqa: E402

PILOT = os.path.join(ROOT, "experiments", "hazir_model_pilotu")
CLAP, CLAP_RATE, WIN, PASST_RATE = "laion/larger_clap_music", 48000, 10.0, 32000
STYLE_TEXT = {"ambient": "ambient", "chillout": "chillout", "classical": "classical", "easylistening": "easy listening",
              "electronic": "electronic", "jazz": "jazz", "lofi": "lofi hip hop", "newage": "new age",
              "other": "instrumental", "soundtrack": "soundtrack"}
ORDER = ("gercek", "vae_tavan", "seslestirici", "zincir", "v2b", "v2", "sifirdan")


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


def fad_vggish(clips, out, log):
    """FAD-VGGish of every system against gercek; gercek's row = half A vs half B. Directories of copies under
    olcumler/_vggish (the package scores whole folders)."""
    from frechet_audio_distance import FrechetAudioDistance
    fad = FrechetAudioDistance(model_name="vggish", sample_rate=16000, use_pca=False, use_activation=False,
                               verbose=False)
    root = os.path.join(out, "_vggish")

    def folder(name, files):
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        for f in files:
            target = os.path.join(d, os.path.basename(f))
            if not os.path.exists(target):
                shutil.copyfile(f, target)
        return d

    ref = [f for f, _ in clips["gercek"]]
    ref_dir = folder("gercek", ref)
    result = {"gercek": float(fad.score(folder("gercek_A", ref[0::2]), folder("gercek_B", ref[1::2])))}
    for system, items in clips.items():
        if system != "gercek":
            result[system] = float(fad.score(ref_dir, folder(system, [f for f, _ in items])))
        log(f"olc: FAD-VGGish {system} {result[system]:.3f}")
    shutil.rmtree(root)
    return result


def sources(clip_root, limit):
    style_of = {m["name"]: m["style"] for m in measure_jobs()}
    clips = {}
    for system in ORDER:
        files = sorted(glob.glob(os.path.join(clip_root, system, "*.wav")))[:limit]
        if not files:
            raise SystemExit(f"olc: no clips for {system}")
        clips[system] = [(f, style_of[os.path.basename(f)[:-4]]) for f in files]
    return clips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=MEASURE_CLIPS, help="code test only: another clip root")
    p.add_argument("--cikti", default=MEASURES, help="code test only: another output folder")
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
    clips = sources(args.kesitler, args.limit)
    os.makedirs(args.cikti, exist_ok=True)
    vggish = fad_vggish(clips, args.cikti, log)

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
    real_styles = np.array([s for _, s in clips["gercek"]])
    style_mean = {s: probs["gercek"][real_styles == s].mean(0) for s in styles if (real_styles == s).any()}

    def kl(p_, q_):
        p_, q_ = np.clip(p_, 1e-10, 1), np.clip(q_, 1e-10, 1)
        return float((p_ * np.log(p_ / q_)).sum())

    for system, rows in per_clip.items():
        for i, row in enumerate(rows):
            if system == "gercek":
                others = [j for j in np.where(real_styles == row["style"])[0] if j != i]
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
    result = {"sigma": sigma, "E1_threshold": threshold, "reference": "gercek (test set)",
              "reference_clips": len(clips["gercek"]), "systems": {}}
    for system, rows in per_clip.items():
        if system == "gercek":
            fad, kd = frechet(lhalf_a, lhalf_b), kad(half_a, half_b, sigma)
        else:
            fad, kd = frechet(np.concatenate(lemb[system]), lref), kad(np.concatenate(emb[system]), ref_w, sigma)
        result["systems"][system] = {
            "clips": len(rows), "FAD_VGGish": vggish[system], "FAD_CLAP": fad, "KAD_CLAP": kd,
            "CLAP_stil": float(np.mean([r["clap_style"] for r in rows])),
            "CLAP_stil_dogruluk": float(np.mean([r["clap_style_correct"] for r in rows])),
            "KL_PaSST": float(np.mean([r["kl_passt"] for r in rows])),
            **{k: float(np.mean([r[k] for r in rows])) for k in ("PQ", "PC", "CE", "CU")},
            "E1_over": int(sum(r["over_E1"] for r in rows))}
        s = result["systems"][system]
        log(f"olc: {system}: FAD-VGGish {s['FAD_VGGish']:.3f} FAD-CLAP {s['FAD_CLAP']:.3f} KAD {s['KAD_CLAP']:.2f} "
            f"CLAP-stil {s['CLAP_stil']:.3f} ({s['CLAP_stil_dogruluk']:.2f}) KL {s['KL_PaSST']:.3f} PQ {s['PQ']:.2f} "
            f"E1 {s['E1_over']}/{len(rows)}")
    with open(os.path.join(args.cikti, "olcum.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.cikti, "kesit_olcumleri.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(per_clip["gercek"][0]))
        writer.writeheader()
        for rows in per_clip.values():
            writer.writerows(rows)
    table(args.cikti)


def table(folder):
    with open(os.path.join(folder, "olcum.json"), encoding="utf-8") as f:
        res = json.load(f)["systems"]
    cols = [("FAD_VGGish", "FAD-VGGish ↓", 3), ("FAD_CLAP", "FAD-CLAP ↓", 3), ("KAD_CLAP", "KAD ↓", 1),
            ("CLAP_stil", "CLAP stil ↑", 3), ("CLAP_stil_dogruluk", "Stil doğruluk ↑", 2), ("KL_PaSST", "KL-PaSST ↓", 2),
            ("PQ", "PQ ↑", 2), ("PC", "PC", 2), ("CE", "CE ↑", 2), ("CU", "CU ↑", 2), ("E1_over", "E1", 0),
            ("clips", "Kesit", 0)]
    lines = ["| Kaynak | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for s in ORDER:
        if s in res:
            lines.append(f"| {s} | " + " | ".join(f"{res[s][k]:.{d}f}" for k, _, d in cols) + " |")
    text = ("# Test seti ölçüm tablosu (yalnızca raporlanır, karara girmez)\n\n"
            "Referans: test setinin 297 parçasının orta 20 sn'si (gercek). gercek satırı: referansın A ve B yarıları "
            "birbirine karşı (taban).\n\n" + "\n".join(lines) + "\n")
    path = os.path.join(folder, "nota.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            nota = json.load(f)
        keys = ["nota_f1", "kare_f1", "kroma_dogruluk", "kroma_r"]
        text += ("\n## Nota takibi (Basic Pitch; çıktı, girdi rulosuna karşı; 25 kare/sn, kesilen 20 sn)\n\n"
                 "| Kaynak | Nota F1 (başlangıç, 50 ms) ↑ | Kare F1 ↑ | Kroma melodi doğruluğu ↑ | Kroma korelasyonu ↑ | Kesit |\n"
                 "|---|---|---|---|---|---|\n")
        for s, v in nota["following"].items():
            text += f"| {s} | " + " | ".join(f"{v[k]:.3f}" for k in keys) + f" | {v['clips']} |\n"
        feats = list(next(iter(nota["oa"].values())))
        text += ("\n## Sembolik melodi istatistikleri: gerçeğe örtüşme alanı (OA, Yang ve Lerch 2020) ↑\n\n| Kaynak | "
                 + " | ".join(feats) + " | ortalama |\n" + "|---" * (len(feats) + 2) + "|\n")
        for s, v in nota["oa"].items():
            text += f"| {s} | " + " | ".join(f"{v[k]:.3f}" for k in feats) + f" | {np.mean(list(v.values())):.3f} |\n"
    with open(os.path.join(folder, "olcum_tablosu.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
