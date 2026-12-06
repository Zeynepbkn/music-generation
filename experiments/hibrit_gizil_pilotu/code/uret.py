"""Hybrid pilot, steps 5-6 generation (on_kayit_karar_kurali.md §2, §5, §6) with best.pt; nothing here is listened to
for choosing settings (they are fixed in §2: Euler 50 steps, CFG 3, 30 s generated, 5-25 s kept).

--asama kontrol  §5: 40 hybrid clips, the styles of the 40 v2 ranking prompts, seed 2000 + prompt index
                 -> kesitler/kontrol/hibrit/<clip>.wav
--asama dinleme  §6 (only if olcumler/kontrol.json allows the listening): the 20 groups of ortak.listening_groups,
                 seed n for group n: hybrid (style label only) and ace_sifir (no fine-tuning, caption "<style>,
                 instrumental", 8 steps, shift 3) -> kesitler/dinleme/{hibrit,ace_sifir}/gNN.wav, dinleme/gruplar.json
Clips are mono (channel mean), 48 kHz, PCM 16; finished clips are skipped. --checkpoint/--cikti only for code tests.
Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hibrit_gizil_pilotu/kod/uret.py --asama kontrol"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import LatentDiT, sample  # noqa: E402
from ortak import (CHECK_CLIPS, CHECK_SEED_BASE, CUT, EXP, LISTEN, LISTEN_CLIPS, MEASURES, RANK_PROMPTS, ROOT,  # noqa: E402
                   VAE_DIR, VAE_RATE, Log, listening_groups)


class Hybrid:
    def __init__(self, cfg, checkpoint, stats):
        from diffusers import AutoencoderOobleck
        self.cfg, self.styles = cfg, cfg["styles"]
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        self.step = state["step"]
        self.model = LatentDiT(cfg["model"], len(self.styles), cfg["data"]["window_frames"]).to("cuda").eval()
        self.model.load_state_dict(state["model"])
        self.vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to("cuda").eval()
        self.mean = torch.tensor(stats["mean"], device="cuda")
        self.std = torch.tensor(stats["std"], device="cuda")

    def clip(self, style, seed):
        scfg = self.cfg["sample"]
        frames = round(scfg["seconds"] * 25)
        g = torch.Generator(device="cuda").manual_seed(seed)
        z = sample(self.model, torch.tensor([self.styles.index(style)], device="cuda"), frames,
                   self.cfg["model"]["latent_channels"], scfg["steps"], scfg["cfg_scale"], g)[0] * self.std + self.mean
        with torch.no_grad():
            wav = self.vae.decode(z.T[None].float()).sample[0].float().cpu().numpy().mean(axis=0)
        return wav[int(CUT[0] * VAE_RATE):int(CUT[1] * VAE_RATE)]

    def write(self, jobs, out, log):
        """jobs: (name, style, seed); a silent or non-finite clip stops the script (§6: technical errors are logged)."""
        os.makedirs(out, exist_ok=True)
        new = 0
        for name, style, seed in jobs:
            path = os.path.join(out, f"{name}.wav")
            if os.path.exists(path):
                continue
            wav = self.clip(style, seed)
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-3:
                raise SystemExit(f"uret: {name} ({style}, seed {seed}) silent or non-finite")
            sf.write(path, np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
            new += 1
        log(f"uret: hibrit {len(jobs)} clips ({new} new) -> {os.path.relpath(out, EXP)} (best.pt step {self.step})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["kontrol", "dinleme"], required=True)
    p.add_argument("--checkpoint", default=os.path.join(EXP, "checkpoints", "best.pt"))
    p.add_argument("--cikti", help="code test only: write here instead of kesitler/")
    p.add_argument("--istatistik", help="code test only: another channel-statistics file")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.istatistik or os.path.join(cfg["data"]["latent_dir"], "istatistik.json"), encoding="utf-8") as f:
        stats = json.load(f)

    if args.asama == "kontrol":
        with open(RANK_PROMPTS, encoding="utf-8") as f:
            prompts = json.load(f)
        jobs = [(p["clip"], p["style"], CHECK_SEED_BASE + p["index"]) for p in prompts]
        Hybrid(cfg, args.checkpoint, stats).write(jobs, args.cikti or CHECK_CLIPS, log)
        return

    if not args.cikti:
        with open(os.path.join(MEASURES, "kontrol.json"), encoding="utf-8") as f:
            check = json.load(f)
        if not check["listening"]:
            raise SystemExit(f"uret: §5 decision is '{check['decision']}', no listening clips")
    groups = listening_groups(cfg["styles"])
    out = args.cikti or LISTEN_CLIPS
    listen = args.cikti or LISTEN
    os.makedirs(listen, exist_ok=True)
    with open(os.path.join(listen, "gruplar.json"), "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2)
    hybrid = Hybrid(cfg, args.checkpoint, stats)
    hybrid.write([(g["name"], g["style"], g["seed"]) for g in groups], os.path.join(out, "hibrit"), log)
    del hybrid
    torch.cuda.empty_cache()

    # both pilots have a module called ortak: import the pretrained pilot's Generator against its own ortak
    ours = sys.modules.pop("ortak")
    sys.path.insert(0, os.path.join(ROOT, "experiments", "hazir_model_pilotu", "kod"))
    import ortak as pilot  # noqa: E402
    from v2_aday_uret import Generator  # noqa: E402
    sys.modules["ortak"] = ours
    prompts = [{"clip": g["name"], "index": g["seed"],
                "caption": ", ".join(dict.fromkeys([pilot.STYLE_TEXT[g["style"]], "instrumental"]))} for g in groups]
    log(f"uret: ace_sifir captions e.g. '{prompts[0]['caption']}', '{prompts[-1]['caption']}'")
    gen = Generator(log)  # changes the working directory to tools/ACE-Step-1.5; every path here is absolute
    gen.use(None, 0.0)
    gen.run("ace_sifir", prompts, 0, os.path.join(out, "ace_sifir"))
    log("uret: dinleme clips done (sifirdan comes from sifirdan_uret.py, project environment)")


if __name__ == "__main__":
    main()
