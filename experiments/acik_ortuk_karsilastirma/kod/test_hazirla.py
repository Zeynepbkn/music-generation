"""acik_ortuk_karsilastirma on_kayit §3: the sealed test set, read only, prepared with exactly the train/validation code.

--asama gizil (ACE environment, GPU): every test track -> frozen ACE-Step VAE latents, the code of
    hibrit_gizil_pilotu/kod/gizil_cikar.py (tiled_vae_encode, 30 s chunks) -> data/cache/ace_vae_latents/test/.
    The normalisation statistics stay the train ones (istatistik.json is not touched).
--asama rulo (project environment, CPU): the time-correct Basic Pitch rolls of asama1_seslestirici/kod/nota_rulosu.py
    (transcribe + pool, same labeler, same frames as the latent) -> data/cache/basic_pitch_roll_25fps_v2/test/.
Resumable, atomic writes. Nothing here feeds any model or setting choice (on_kayit §3).
    tools/acestep_env/Scripts/python experiments/acik_ortuk_karsilastirma/kod/test_hazirla.py --asama gizil
    python -X utf8 experiments/acik_ortuk_karsilastirma/kod/test_hazirla.py --asama rulo"""
import argparse
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import A1, LATENT_FPS, LATENTS, ROLLS, ROOT, VAE_DIR, VAE_RATE, Log, test_rows  # noqa: E402

sys.path.insert(0, ROOT)


def latents(rows, log, limit_out=None):
    import librosa
    import torch
    sys.path.insert(0, os.path.join(ROOT, "tools", "ACE-Step-1.5"))
    from acestep.training_v2.preprocess_vae import tiled_vae_encode
    from diffusers import AutoencoderOobleck
    vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to("cuda").eval()
    out = limit_out or os.path.join(LATENTS, "test")
    os.makedirs(out, exist_ok=True)
    todo = [r for r in rows if not os.path.exists(os.path.join(out, f"{r['track_id']}.npy"))]
    log(f"test_hazirla: gizil {len(rows)} test tracks, {len(todo)} to do -> {out}")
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
        os.replace(target + ".tmp.npy", target)
        if n % 50 == 0 or n == len(todo):
            log(f"test_hazirla: gizil {n}/{len(todo)}")


def rolls(rows, log, latent_dir=None, limit_out=None):
    spec = importlib.util.spec_from_file_location("a1_nota_rulosu", os.path.join(A1, "kod", "nota_rulosu.py"))
    sys.path.insert(0, os.path.join(A1, "kod"))
    nr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nr)  # transcribe, pool, frame_starts of stage 1 (its own ortak only gives paths)
    from src.data.basic_pitch_backend import load_labeler
    labeler = load_labeler()
    lat = latent_dir or os.path.join(LATENTS, "test")
    out = limit_out or os.path.join(ROLLS, "test")
    os.makedirs(out, exist_ok=True)
    todo = [r for r in rows if not os.path.exists(os.path.join(out, f"{r['track_id']}.npy"))]
    log(f"test_hazirla: rulo {len(rows)} test tracks, {len(todo)} to do -> {out}")
    for n, r in enumerate(todo, start=1):
        frames = len(np.load(os.path.join(lat, f"{r['track_id']}.npy"), mmap_mode="r"))
        note = nr.transcribe(r["path"], labeler)
        if not np.isfinite(note).all():
            raise SystemExit(f"{r['track_id']}: non-finite posteriorgram")
        covered = nr.frame_starts(len(note))[-1] * LATENT_FPS
        if covered < frames - 2:
            raise SystemExit(f"{r['track_id']}: notes cover {covered:.0f} of {frames} latent frames")
        target = os.path.join(out, f"{r['track_id']}.npy")
        np.save(target + ".tmp.npy", nr.pool(note, frames))
        os.replace(target + ".tmp.npy", target)
        if n % 50 == 0 or n == len(todo):
            log(f"test_hazirla: rulo {n}/{len(todo)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["gizil", "rulo"], required=True)
    p.add_argument("--kod-testi", help="code test only: a VALIDATION track id, written under this scratch folder")
    p.add_argument("--cikti", help="code test only: scratch folder")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    if args.kod_testi:  # never touches the test set
        import csv
        from ortak import MANIFEST
        with open(MANIFEST, encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["track_id"] == args.kod_testi and r["split"] == "validation"]
        if args.asama == "gizil":
            latents(rows, log, os.path.join(args.cikti, "gizil"))
        else:
            rolls(rows, log, os.path.join(LATENTS, "validation"), os.path.join(args.cikti, "rulo"))
        return
    rows = test_rows()
    if args.asama == "gizil":
        latents(rows, log)
    else:
        rolls(rows, log)


if __name__ == "__main__":
    main()
