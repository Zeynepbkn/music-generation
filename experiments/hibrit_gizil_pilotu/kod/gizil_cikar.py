"""Hybrid pilot, step 3: every train and validation track -> frozen ACE-Step VAE latents (whole track).

48 kHz stereo -> acestep.training_v2.preprocess_vae.tiled_vae_encode (ACE-Step's own training path: 30 s chunks,
2 s overlap, latent_dist.sample(), no scaling), checked in ilk_kontrol.py. Saves float16 (frames, 64) to
<latent_dir>/<split>/<track_id>.npy; resumable. Afterwards the per-channel mean/std over all train frames ->
<latent_dir>/istatistik.json. Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hibrit_gizil_pilotu/kod/gizil_cikar.py"""
import json
import os
import sys
import time

import librosa
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import EXP, ROOT, VAE_DIR, VAE_RATE, Log  # noqa: E402

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "ACE-Step-1.5"))
from src.data.mel_dataset import load_split  # noqa: E402


def main():
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    from acestep.training_v2.preprocess_vae import tiled_vae_encode
    from diffusers import AutoencoderOobleck
    vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to("cuda").eval()
    root = cfg["data"]["latent_dir"]
    for split in ("validation", "train"):
        rows = [r for r in load_split(cfg["data"]["manifest"], split) if not r.get("exclude_reason")]
        out = os.path.join(root, split)
        os.makedirs(out, exist_ok=True)
        todo = [r for r in rows if not os.path.exists(os.path.join(out, f"{r['track_id']}.npy"))]
        log(f"gizil_cikar: {split} {len(rows)} tracks, {len(todo)} to do")
        start, audio_s = time.time(), 0.0
        for n, r in enumerate(todo, start=1):
            wav, _ = librosa.load(r["path"], sr=VAE_RATE, mono=False)
            wav = np.atleast_2d(wav)
            if wav.shape[0] == 1:
                wav = np.repeat(wav, 2, axis=0)
            z = tiled_vae_encode(vae, torch.from_numpy(wav).float()[None], torch.float32, chunk_size=VAE_RATE * 30)[0]
            if not torch.isfinite(z).all():
                raise SystemExit(f"{r['track_id']}: non-finite latents")
            target = os.path.join(out, f"{r['track_id']}.npy")
            np.save(target + ".tmp.npy", z.numpy().astype(np.float16))
            os.replace(target + ".tmp.npy", target)  # a crash never leaves a half-written latent
            audio_s += wav.shape[1] / VAE_RATE
            if n % 100 == 0 or n == len(todo):
                elapsed = time.time() - start
                log(f"gizil_cikar: {split} {n}/{len(todo)}, {audio_s / 3600:.1f} h audio in {elapsed / 3600:.2f} h, "
                    f"ETA {(len(todo) - n) * elapsed / n / 3600:.2f} h")

    total, s1, s2 = 0, np.zeros(64), np.zeros(64)
    for r in load_split(cfg["data"]["manifest"], "train"):
        if r.get("exclude_reason"):
            continue
        z = np.load(os.path.join(root, "train", f"{r['track_id']}.npy")).astype(np.float64)
        total, s1, s2 = total + len(z), s1 + z.sum(0), s2 + (z * z).sum(0)
    mean = s1 / total
    std = np.sqrt(s2 / total - mean ** 2)
    with open(os.path.join(root, "istatistik.json"), "w", encoding="utf-8") as f:
        json.dump({"frames": int(total), "hours": total / 25 / 3600, "mean": mean.tolist(), "std": std.tolist()}, f)
    log(f"gizil_cikar: done; train {total} frames ({total / 25 / 3600:.1f} h), channel std {std.min():.3f}-{std.max():.3f}")


if __name__ == "__main__":
    main()
