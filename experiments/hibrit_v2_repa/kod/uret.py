"""hibrit_v2_repa generation (on_kayit_karar_kurali.md §2, §4, §5); fixed settings, no tuning by ear.

--asama olcum    §4: 100 clips (10 styles x seeds 3000-3009) from hibrit_v2 (EMA best.pt), hibrit_v1
                 (hibrit_gizil_pilotu best.pt) and ace_sifir (no fine-tuning, caption "<style>, instrumental")
                 -> kesitler/olcum/<system>/<style>_<seed>.wav
--asama dinleme  §5 (only if olcumler/kontrol.json allows it): the 20 groups of ortak.listening_groups, seed 100 + n
                 -> kesitler/dinleme/{hibrit_v2,hibrit_v1}/gNN.wav, dinleme/gruplar.json
Clips: 30 s generated, 5-25 s kept, mono, 48 kHz, PCM 16; finished clips are skipped. ACE environment:
    tools/acestep_env/Scripts/python experiments/hibrit_v2_repa/kod/uret.py --asama olcum"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import (CUT, EXP, LATENTS, LISTEN, LISTEN_CLIPS, MEASURE_CLIPS, MEASURES, PILOT, ROOT, V1,  # noqa: E402
                   VAE_DIR, VAE_RATE, Log, listening_groups, measure_jobs)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Hybrid:
    """version 'v2': this experiment's EMA best.pt; 'v1': hibrit_gizil_pilotu best.pt with its own model code."""

    def __init__(self, version, vae, stats, checkpoint=None):
        exp = EXP if version == "v2" else V1
        with open(os.path.join(exp, "config.yaml"), encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.code = load_module(f"{version}_model", os.path.join(exp, "kod", "model.py"))
        checkpoint = checkpoint or os.path.join(exp, "checkpoints", "best.pt")
        self.name, self.styles = f"hibrit_{version}", self.cfg["styles"]
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        self.step = state["step"]
        self.model = self.code.LatentDiT(self.cfg["model"], len(self.styles),
                                         self.cfg["data"]["window_frames"]).cuda().eval()
        self.model.load_state_dict(state["ema" if version == "v2" else "model"])
        self.vae = vae
        self.mean = torch.tensor(stats["mean"], device="cuda")
        self.std = torch.tensor(stats["std"], device="cuda")

    def clip(self, style, seed):
        s = self.cfg["sample"]
        g = torch.Generator(device="cuda").manual_seed(seed)
        z = self.code.sample(self.model, torch.tensor([self.styles.index(style)], device="cuda"), round(s["seconds"] * 25),
                             self.cfg["model"]["latent_channels"], s["steps"], s["cfg_scale"], g)[0]
        z = z * self.std + self.mean
        with torch.no_grad():
            wav = self.vae.decode(z.T[None].float()).sample[0].float().cpu().numpy().mean(axis=0)
        return wav[int(CUT[0] * VAE_RATE):int(CUT[1] * VAE_RATE)]

    def write(self, jobs, out, log):
        os.makedirs(out, exist_ok=True)
        new = 0
        for name, style, seed in jobs:
            path = os.path.join(out, f"{name}.wav")
            if os.path.exists(path):
                continue
            wav = self.clip(style, seed)
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-3:
                raise SystemExit(f"uret: {self.name} {name} ({style}, seed {seed}) silent or non-finite")
            sf.write(path, np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
            new += 1
        log(f"uret: {self.name} {len(jobs)} clips ({new} new) -> {os.path.relpath(out, EXP)} (step {self.step})")


def ace(jobs, out, log):
    """ace_sifir through the pretrained pilot's Generator (imported against its own ortak); jobs: (name, style, seed)."""
    ours = sys.modules.pop("ortak")
    sys.path.insert(0, os.path.join(PILOT, "kod"))
    import ortak as pilot  # noqa: E402
    from v2_aday_uret import Generator  # noqa: E402
    sys.modules["ortak"] = ours
    prompts = [{"clip": name, "index": seed,
                "caption": ", ".join(dict.fromkeys([pilot.STYLE_TEXT[style], "instrumental"]))}
               for name, style, seed in jobs]
    cwd = os.getcwd()
    gen = Generator(log)  # changes the working directory to tools/ACE-Step-1.5; every path here is absolute
    gen.use(None, 0.0)
    gen.run("ace_sifir", prompts, 0, out)
    os.chdir(cwd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["olcum", "dinleme"], required=True)
    p.add_argument("--sistemler", default="hibrit_v2,hibrit_v1,ace_sifir")
    p.add_argument("--checkpoint", help="code test only: another hibrit_v2 checkpoint")
    p.add_argument("--cikti", help="code test only: write here instead of kesitler/")
    p.add_argument("--limit", type=int, help="code test only: first N jobs")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    systems = args.sistemler.split(",")
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        styles = yaml.safe_load(f)["styles"]
    with open(os.path.join(LATENTS, "istatistik.json"), encoding="utf-8") as f:
        stats = json.load(f)
    if args.asama == "olcum":
        jobs, root = measure_jobs(styles)[:args.limit], args.cikti or MEASURE_CLIPS
    else:
        if not args.cikti:
            with open(os.path.join(MEASURES, "kontrol.json"), encoding="utf-8") as f:
                check = json.load(f)
            if not check["listening"]:
                raise SystemExit(f"uret: §4 decision is '{check['decision']}', no listening clips")
        groups = listening_groups(styles)[:args.limit]
        if not args.cikti:
            os.makedirs(LISTEN, exist_ok=True)
            with open(os.path.join(LISTEN, "gruplar.json"), "w", encoding="utf-8") as f:
                json.dump(groups, f, indent=2)
        jobs, root = [(g["name"], g["style"], g["seed"]) for g in groups], args.cikti or LISTEN_CLIPS
    from diffusers import AutoencoderOobleck
    vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to("cuda").eval()
    for version in ("v2", "v1"):
        if f"hibrit_{version}" in systems:
            h = Hybrid(version, vae, stats, args.checkpoint if version == "v2" else None)
            h.write(jobs, os.path.join(root, h.name), log)
            del h
            torch.cuda.empty_cache()
    del vae
    torch.cuda.empty_cache()
    if "ace_sifir" in systems and args.asama == "olcum":
        ace(jobs, os.path.join(root, "ace_sifir"), log)


if __name__ == "__main__":
    main()
