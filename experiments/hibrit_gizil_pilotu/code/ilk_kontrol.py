"""Hybrid pilot, §3 of the pre-registration: does the frozen ACE-Step VAE carry our data? No listening.

The 40 validation tracks of LoRA v2's ranking prompts, 4 per style (amendment: newage has only 3 unused tracks).
The middle 20 s at 48 kHz stereo -> vae.encode(x).latent_dist.sample() (ACE-Step's own training path, no scaling)
-> vae.decode. PQ (Audiobox Aesthetics) of the real and the reconstructed clips, log-mel L1 in dB between them, and
the encode/decode speed. Condition: PQ(reconstruction) >= PQ(real) - 0.3.
Writes ilk_kontrol/{gercek,yeniden}/<clip>.wav, ilk_kontrol/kesitler.csv and ilk_kontrol/sonuc.json.
Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hibrit_gizil_pilotu/kod/ilk_kontrol.py"""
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import EXP, PILOT_PROMPTS, RANK_PROMPTS, ROOT, VAE_DIR, VAE_RATE, Log  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.mel_dataset import load_split  # noqa: E402

SECONDS, PER_STYLE, MARGIN = 20.0, 4, 0.3
OUT = os.path.join(EXP, "ilk_kontrol")


def pick_tracks():
    """The 40 ranking-prompt tracks of LoRA v2 (pre-registration amendment of 24 Nov 2026)."""
    with open(RANK_PROMPTS, encoding="utf-8") as f:
        prompts = json.load(f)
    return [(p["clip"], {"track_id": p["track_id"], "style": p["style"], "path": p["path"]}) for p in prompts]


def log_mel_db(wav):
    mel = librosa.feature.melspectrogram(y=wav, sr=VAE_RATE, n_fft=2048, hop_length=480, n_mels=128)
    return librosa.power_to_db(mel, ref=1.0, amin=1e-10)


def main():
    os.chdir(ROOT)
    log = Log()
    from diffusers import AutoencoderOobleck
    from audiobox_aesthetics.infer import initialize_predictor
    vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to("cuda").eval()
    aes = initialize_predictor()
    for sub in ("gercek", "yeniden"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    rows, enc_s, dec_s, stats = [], 0.0, 0.0, []
    for clip, r in pick_tracks():
        total = librosa.get_duration(path=r["path"])
        wav, _ = librosa.load(r["path"], sr=VAE_RATE, mono=False, offset=max(0.0, (total - SECONDS) / 2),
                              duration=SECONDS)
        wav = np.atleast_2d(wav)
        if wav.shape[0] == 1:
            wav = np.repeat(wav, 2, axis=0)
        x = torch.from_numpy(wav).float()[None].to("cuda")
        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            z = vae.encode(x).latent_dist.sample()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            y = vae.decode(z).sample
            torch.cuda.synchronize()
            t2 = time.perf_counter()
        enc_s, dec_s = enc_s + t1 - t0, dec_s + t2 - t1
        stats.append(z[0].float().cpu().numpy())  # (64, frames)
        rec = y[0, :, :wav.shape[1]].float().cpu().numpy()
        if not np.isfinite(rec).all():
            raise SystemExit(f"{clip}: non-finite reconstruction")
        sf.write(os.path.join(OUT, "gercek", f"{clip}.wav"), wav.T, VAE_RATE, subtype="PCM_16")
        sf.write(os.path.join(OUT, "yeniden", f"{clip}.wav"), np.clip(rec, -1, 1).T, VAE_RATE, subtype="PCM_16")
        l1 = float(np.abs(log_mel_db(wav.mean(0)) - log_mel_db(rec.mean(0))).mean())
        rows.append({"clip": clip, "track_id": r["track_id"], "style": r["style"], "frames": z.shape[-1],
                     "mel_l1_db": round(l1, 3)})

    def pq(sub):
        values = []
        for i in range(0, len(rows), 8):
            batch = []
            for row in rows[i:i + 8]:
                w, sr = sf.read(os.path.join(OUT, sub, f"{row['clip']}.wav"), dtype="float32", always_2d=True)
                batch.append({"path": torch.from_numpy(w.T.copy()), "sample_rate": sr})
            values += [v["PQ"] for v in aes.forward(batch)]
        return values

    for row, real, rec in zip(rows, pq("gercek"), pq("yeniden")):
        row.update(PQ_gercek=round(real, 4), PQ_yeniden=round(rec, 4))
    z_all = np.concatenate(stats, axis=1)
    audio_s = SECONDS * len(rows)
    result = {"clips": len(rows), "PQ_gercek": float(np.mean([r["PQ_gercek"] for r in rows])),
              "PQ_yeniden": float(np.mean([r["PQ_yeniden"] for r in rows])),
              "mel_l1_db": float(np.mean([r["mel_l1_db"] for r in rows])),
              "frames_per_second": rows[0]["frames"] / SECONDS, "latent_channels": int(z_all.shape[0]),
              "latent_mean": float(z_all.mean()), "latent_std": float(z_all.std()),
              "latent_channel_std_min_max": [float(z_all.std(1).min()), float(z_all.std(1).max())],
              "encode_x_realtime": audio_s / enc_s, "decode_x_realtime": audio_s / dec_s}
    result["PQ_fark"] = result["PQ_yeniden"] - result["PQ_gercek"]
    result["passes"] = result["PQ_fark"] >= -MARGIN
    result["per_style_PQ_fark"] = {s: float(np.mean([r["PQ_yeniden"] - r["PQ_gercek"] for r in rows if r["style"] == s]))
                                   for s in sorted({r["style"] for r in rows})}
    with open(os.path.join(OUT, "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log(f"ilk_kontrol: PQ real {result['PQ_gercek']:.3f} reconstruction {result['PQ_yeniden']:.3f} "
        f"(diff {result['PQ_fark']:+.3f}, needs >= -{MARGIN}) -> {'PASS' if result['passes'] else 'FAIL'}; "
        f"mel L1 {result['mel_l1_db']:.2f} dB; {result['frames_per_second']:.1f} frames/s x {result['latent_channels']}; "
        f"encode {result['encode_x_realtime']:.0f}x, decode {result['decode_x_realtime']:.0f}x real time")


if __name__ == "__main__":
    main()
