"""acik_ortuk_karsilastirma §4 and §6: clips of the DiT systems on the frozen ACE VAE (sifirdan: sifirdan_uret.py).

Fixed settings, no tuning by ear: each system's own config `sample` (50 Euler steps, CFG 3.0, 30 s window, 5-25 s
kept), 48 kHz mono PCM 16. Finished clips are skipped.
  v2b           this experiment's EMA best.pt (MIDI-REPA recipe), style only
  v2            hibrit_v2_repa EMA best.pt, style only (measurement set only: effect of the roll fix)
  seslestirici  asama1 EMA best.pt with the roll of a real test track (middle 30 s window) and its style
  zincir        asama2 composer EMA best.pt -> roll (saved as uint8 and rendered from that, as asama2 uret.py) ->
                the same sesleştirici; composer and sesleştirici use the same seed
  vae_tavan     the test track's own latents of the window, decoded (note-following ceiling; measurement set only)
  gercek        the original audio of the same kept 20 s
--asama dinleme  ortak.listening_groups (30 groups, seed 300 + n): gercek = the 'ref' track, seslestirici = the
                 'notes' track, zincir, v2b -> kesitler/dinleme/<condition>/gNN.wav, dinleme/gruplar.json
--asama olcum    ortak.measure_jobs (297 test tracks, seed 5000 + i): gercek, vae_tavan, seslestirici (the track's
                 own notes), zincir, v2b, v2 -> kesitler/olcum/<system>/<track_id>.wav
ACE environment, project root:
    tools/acestep_env/Scripts/python experiments/acik_ortuk_karsilastirma/kod/uret.py --asama dinleme"""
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ortak import (A1, A2, CLIPS, CUT, EXP, LATENT_FPS, LATENTS, LISTEN, LISTEN_CLIPS, MEASURE_CLIPS, ROOT, V2,  # noqa: E402
                   VAE_DIR, VAE_RATE, WINDOW, ZINCIR_ROLLS, Log, listening_groups, measure_jobs, roll_file,
                   window_start)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def yaml_load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ema_model(cls, cfg, checkpoint, *extra):
    model = cls(cfg["model"], *extra).cuda().eval()
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    model.load_state_dict(state["ema"])
    return model, state["step"]


class Systems:
    def __init__(self, v2b_checkpoint=None):
        from diffusers import AutoencoderOobleck
        with open(os.path.join(LATENTS, "istatistik.json"), encoding="utf-8") as f:
            stats = json.load(f)
        self.mean = torch.tensor(stats["mean"], device="cuda")
        self.std = torch.tensor(stats["std"], device="cuda")
        self.vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to("cuda").eval()
        # asama1 model.py must be the module named "model": besteci_model.py imports Block from it by that name
        self.m1 = load_module("model", os.path.join(A1, "kod", "model.py"))
        self.mc = load_module("besteci_model", os.path.join(A2, "kod", "besteci_model.py"))
        self.mb = load_module("v2b_model", os.path.join(HERE, "model.py"))
        self.cfg1, self.cfg2 = yaml_load(os.path.join(A1, "config.yaml")), yaml_load(os.path.join(A2, "config.yaml"))
        self.cfgb, self.cfgv2 = yaml_load(os.path.join(EXP, "config.yaml")), yaml_load(os.path.join(V2, "config.yaml"))
        self.styles = self.cfgb["styles"]
        for cfg in (self.cfg1, self.cfg2, self.cfgv2):
            if cfg["styles"] != self.styles:
                raise SystemExit("uret: style lists differ between systems")
        n = len(self.styles)
        self.ses, self.step_ses = ema_model(self.m1.NoteDiT, self.cfg1, os.path.join(A1, "checkpoints", "best.pt"), n,
                                            self.cfg1["data"]["window_frames"])
        self.bes, self.step_bes = ema_model(self.mc.RollDiT, self.cfg2, os.path.join(A2, "checkpoints", "best.pt"), n,
                                            self.cfg2["data"]["window_frames"])
        with open(os.path.join(ROOT, self.cfg2["data"]["stats"]), encoding="utf-8") as f:
            rs = json.load(f)
        self.roll_mean = torch.tensor(rs["mean"], device="cuda")
        self.roll_std = torch.tensor(rs["std"], device="cuda")
        self.v2b, self.step_v2b = ema_model(self.mb.LatentDiT, self.cfgb,
                                            v2b_checkpoint or os.path.join(EXP, "checkpoints", "best.pt"), n,
                                            self.cfgb["data"]["window_frames"])
        self.v2 = None
        self.roll_out = None  # folder for the composer rolls of the current stage

    def decode_cut(self, z):
        """denormalised latents (WINDOW, 64) -> the kept 20 s, 48 kHz mono."""
        with torch.no_grad():
            wav = self.vae.decode(z.T[None].float()).sample[0].float().cpu().numpy().mean(axis=0)
        return wav[int(CUT[0] * VAE_RATE):int(CUT[1] * VAE_RATE)]

    def gen(self, g):
        return torch.Generator(device="cuda").manual_seed(g)

    def style_only(self, code, model, cfg, style, seed):
        s = cfg["sample"]
        z = code.sample(model, torch.tensor([self.styles.index(style)], device="cuda"), round(s["seconds"] * LATENT_FPS),
                        cfg["model"]["latent_channels"], s["steps"], s["cfg_scale"], self.gen(seed))[0]
        return self.decode_cut(z * self.std + self.mean)

    def render(self, style, roll, seed):
        """roll (WINDOW, 88) float in [0, 1] -> sesleştirici audio, asama1's own sampling settings."""
        s = self.cfg1["sample"]
        z = self.m1.sample(self.ses, torch.tensor([self.styles.index(style)], device="cuda"), roll[None].float().cuda(),
                           self.cfg1["model"]["latent_channels"], s["steps"], s["cfg_scale"], self.gen(seed))[0]
        return self.decode_cut(z * self.std + self.mean)

    # ---- systems: (job) -> wav ----
    def gercek(self, job):
        track, path = job["audio_track"], job["audio_path"]
        start = window_start(track) / LATENT_FPS + CUT[0]
        y, _ = librosa.load(path, sr=VAE_RATE, mono=True, offset=start, duration=CUT[1] - CUT[0])
        return y

    def vae_tavan(self, job):
        track = job["notes_track"]
        start = window_start(track)
        z = np.load(os.path.join(LATENTS, "test", f"{track}.npy"), mmap_mode="r")[start:start + WINDOW]
        return self.decode_cut(torch.from_numpy(np.asarray(z, np.float32)).cuda())

    def seslestirici(self, job):
        track = job["notes_track"]
        start = window_start(track)
        roll = np.load(roll_file(track), mmap_mode="r")[start:start + WINDOW]
        return self.render(job["style"], torch.from_numpy(np.asarray(roll, np.float32) / 255.0), job["seed"])

    def zincir(self, job):
        path = os.path.join(self.roll_out, f"{job['name']}.npy")
        if not os.path.exists(path):
            s = self.cfg2["sample"]
            x = self.mc.sample(self.bes, torch.tensor([self.styles.index(job["style"])], device="cuda"),
                               self.cfg2["data"]["window_frames"], s["steps"], s["cfg_scale"], self.gen(job["seed"]))
            roll = self.mc.to_roll(x, self.roll_mean, self.roll_std)[0]
            if not torch.isfinite(roll).all():
                raise SystemExit(f"uret: composer roll {job['name']} non-finite")
            os.makedirs(self.roll_out, exist_ok=True)
            np.save(path, np.round(roll.cpu().numpy() * 255).astype(np.uint8))
        roll = np.load(path).astype(np.float32) / 255.0  # always rendered from the saved uint8 roll (asama2)
        return self.render(job["style"], torch.from_numpy(roll), job["seed"])

    def v2b_(self, job):
        return self.style_only(self.mb, self.v2b, self.cfgb, job["style"], job["seed"])

    def v2_(self, job):
        if self.v2 is None:
            code = load_module("v2_model", os.path.join(V2, "kod", "model.py"))
            model, step = ema_model(code.LatentDiT, self.cfgv2, os.path.join(V2, "checkpoints", "best.pt"),
                                    len(self.styles), self.cfgv2["data"]["window_frames"])
            self.v2 = (code, model, step)
        return self.style_only(self.v2[0], self.v2[1], self.cfgv2, job["style"], job["seed"])

    def write(self, system, jobs, out, log):
        os.makedirs(out, exist_ok=True)
        fn = {"v2b": self.v2b_, "v2": self.v2_}.get(system) or getattr(self, system)
        new = 0
        for job in jobs:
            target = os.path.join(out, f"{job['name']}.wav")
            if os.path.exists(target):
                continue
            wav = fn(job)
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-3:
                raise SystemExit(f"uret: {system} {job['name']} ({job['style']}, seed {job['seed']}) silent or non-finite")
            sf.write(target, np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
            new += 1
        log(f"uret: {system} {len(jobs)} clips ({new} new) -> {os.path.relpath(out, EXP)} (v2b step {self.step_v2b}, "
            f"seslestirici step {self.step_ses}, besteci step {self.step_bes})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["dinleme", "olcum"], required=True)
    p.add_argument("--sistemler", help="comma-separated subset (default: all of the stage)")
    p.add_argument("--v2b-checkpoint", help="code test only: another v2b checkpoint")
    p.add_argument("--cikti", help="code test only: write clips and rolls under this folder")
    p.add_argument("--limit", type=int, help="code test only: first N jobs")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    styles = yaml_load(os.path.join(EXP, "config.yaml"))["styles"]
    if args.asama == "dinleme":
        groups = listening_groups(styles)[:args.limit]
        jobs = [dict(g, audio_track=g["ref_track"], audio_path=g["ref_path"]) for g in groups]
        systems = ("gercek", "seslestirici", "zincir", "v2b")
        if not args.cikti:
            os.makedirs(LISTEN, exist_ok=True)
            with open(os.path.join(LISTEN, "gruplar.json"), "w", encoding="utf-8") as f:
                json.dump(groups, f, indent=2)
    else:
        jobs = [dict(m, notes_track=m["track_id"], audio_track=m["track_id"], audio_path=m["path"])
                for m in measure_jobs()][:args.limit]
        systems = ("gercek", "vae_tavan", "seslestirici", "zincir", "v2b", "v2")
    if args.sistemler:
        systems = [s for s in systems if s in args.sistemler.split(",")]
    root = os.path.join(args.cikti, "kesitler", args.asama) if args.cikti else (LISTEN_CLIPS if args.asama == "dinleme"
                                                                               else MEASURE_CLIPS)
    gen = Systems(args.v2b_checkpoint)
    gen.roll_out = os.path.join(args.cikti or os.path.dirname(ZINCIR_ROLLS), os.path.basename(ZINCIR_ROLLS), args.asama)
    for system in systems:
        gen.write(system, jobs, os.path.join(root, system), log)


if __name__ == "__main__":
    main()
