"""asama1_seslestirici generation (on_kayit_karar_kurali.md §4-§6); fixed settings, no tuning by ear.

Every clip is the middle 30 s window of a validation track (ortak.window_start, the validation window of egit.py);
5-25 s of it is kept, mono, 48 kHz, PCM 16. Finished clips are skipped.
--asama olcum    §6 measurement set (ortak.measure_tracks, 99 tracks):
                 seslestirici  EMA best.pt with the track's note roll and style, seed 3000 + k
                 vae_tavan     the track's own cached ACE latents decoded (the note-following ceiling)
                 gercek        the same 20 s of the original audio
                 -> kesitler/olcum/<system>/<style>_<k>.wav, olcumler/olcum_parcalari.json
--asama dinleme  §5 listening (ortak.listening_groups, 20 groups, seed 100 + n):
                 seslestirici (the group track's notes), hibrit_v2 (hibrit_v2_repa EMA best.pt, style only),
                 gercek (the same 20 s of the original) -> kesitler/dinleme/<condition>/gNN.wav, dinleme/gruplar.json
ACE environment, project root:
    tools/acestep_env/Scripts/python experiments/iki_asamali_zincir/asama1_seslestirici/kod/uret.py --asama olcum"""
import argparse
import importlib.util
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import NoteDiT, sample  # noqa: E402
from ortak import (CUT, EXP, LATENT_FPS, LATENTS, LISTEN, LISTEN_CLIPS, MEASURE_CLIPS, MEASURES, ROLLS, ROOT, V2,  # noqa: E402
                   VAE_DIR, VAE_RATE, WINDOW, Log, listening_groups, measure_tracks, window_start)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def real_cut(track, path):
    """The original audio of the kept 5-25 s of the track's middle window, 48 kHz mono."""
    start = window_start(track) / LATENT_FPS + CUT[0]
    y, _ = librosa.load(path, sr=VAE_RATE, mono=True, offset=start, duration=CUT[1] - CUT[0])
    return y


class Generators:
    def __init__(self, cfg, stats, checkpoint=None):
        from diffusers import AutoencoderOobleck
        self.cfg, self.styles = cfg, cfg["styles"]
        self.vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to("cuda").eval()
        self.mean = torch.tensor(stats["mean"], device="cuda")
        self.std = torch.tensor(stats["std"], device="cuda")
        checkpoint = checkpoint or os.path.join(EXP, "checkpoints", "best.pt")
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        self.step = state["step"]
        self.model = NoteDiT(cfg["model"], len(self.styles), cfg["data"]["window_frames"]).cuda().eval()
        self.model.load_state_dict(state["ema"])
        self.v2 = None

    def decode_cut(self, z):
        with torch.no_grad():
            wav = self.vae.decode(z.T[None].float()).sample[0].float().cpu().numpy().mean(axis=0)
        return wav[int(CUT[0] * VAE_RATE):int(CUT[1] * VAE_RATE)]

    def seslestirici(self, style, track, seed):
        s = self.cfg["sample"]
        start = window_start(track)
        roll = np.load(os.path.join(ROLLS, "validation", f"{track}.npy"), mmap_mode="r")[start:start + WINDOW]
        roll = torch.from_numpy(np.asarray(roll, np.float32) / 255.0)[None].cuda()
        g = torch.Generator(device="cuda").manual_seed(seed)
        z = sample(self.model, torch.tensor([self.styles.index(style)], device="cuda"), roll,
                   self.cfg["model"]["latent_channels"], s["steps"], s["cfg_scale"], g)[0]
        return self.decode_cut(z * self.std + self.mean)

    def vae_tavan(self, style, track, seed):
        start = window_start(track)
        z = np.load(os.path.join(LATENTS, "validation", f"{track}.npy"), mmap_mode="r")[start:start + WINDOW]
        return self.decode_cut(torch.from_numpy(np.asarray(z, np.float32)).cuda())

    def hibrit_v2(self, style, track, seed):
        if self.v2 is None:
            with open(os.path.join(V2, "config.yaml"), encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            code = load_module("v2_model", os.path.join(V2, "kod", "model.py"))
            model = code.LatentDiT(cfg["model"], len(cfg["styles"]), cfg["data"]["window_frames"]).cuda().eval()
            model.load_state_dict(torch.load(os.path.join(V2, "checkpoints", "best.pt"), map_location="cuda",
                                             weights_only=False)["ema"])
            self.v2 = (code, cfg, model)
        code, cfg, model = self.v2
        s = cfg["sample"]
        g = torch.Generator(device="cuda").manual_seed(seed)
        z = code.sample(model, torch.tensor([cfg["styles"].index(style)], device="cuda"), round(s["seconds"] * 25),
                        cfg["model"]["latent_channels"], s["steps"], s["cfg_scale"], g)[0]
        return self.decode_cut(z * self.std + self.mean)

    def write(self, system, jobs, out, log):
        os.makedirs(out, exist_ok=True)
        new = 0
        for name, style, track, path, seed in jobs:
            target = os.path.join(out, f"{name}.wav")
            if os.path.exists(target):
                continue
            wav = real_cut(track, path) if system == "gercek" else getattr(self, system)(style, track, seed)
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-3:
                raise SystemExit(f"uret: {system} {name} ({style}, {track}, seed {seed}) silent or non-finite")
            sf.write(target, np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
            new += 1
        log(f"uret: {system} {len(jobs)} clips ({new} new) -> {os.path.relpath(out, EXP)} (seslestirici step {self.step})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["olcum", "dinleme"], required=True)
    p.add_argument("--checkpoint", help="code test only: another seslestirici checkpoint")
    p.add_argument("--cikti", help="code test only: write here instead of kesitler/")
    p.add_argument("--limit", type=int, help="code test only: first N jobs")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(LATENTS, "istatistik.json"), encoding="utf-8") as f:
        stats = json.load(f)
    styles = cfg["styles"]
    if args.asama == "olcum":
        tracks = measure_tracks(styles)[:args.limit]
        jobs = [(m["name"], m["style"], m["track_id"], m["path"], m["seed"]) for m in tracks]
        root, systems, record = args.cikti or MEASURE_CLIPS, ("seslestirici", "vae_tavan", "gercek"), MEASURES
    else:
        tracks = listening_groups(styles)[:args.limit]
        jobs = [(g["name"], g["style"], g["track_id"], g["path"], g["seed"]) for g in tracks]
        root, systems, record = args.cikti or LISTEN_CLIPS, ("seslestirici", "hibrit_v2", "gercek"), LISTEN
    if not args.cikti:
        os.makedirs(record, exist_ok=True)
        name = "olcum_parcalari.json" if args.asama == "olcum" else "gruplar.json"
        with open(os.path.join(record, name), "w", encoding="utf-8") as f:
            json.dump(tracks, f, indent=2)
    gen = Generators(cfg, stats, args.checkpoint)
    for system in systems:
        gen.write(system, jobs, os.path.join(root, system), log)


if __name__ == "__main__":
    main()
