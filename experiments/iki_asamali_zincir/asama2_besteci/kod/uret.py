"""asama2_besteci generation (on_kayit_karar_kurali.md §4-§6); fixed settings, no tuning by ear. Finished files skipped.

--asama olcum    §6: for every stage-1 measurement name <style>_<k> (ortak.measure_tracks, 99): composer roll with
                 the style, seed 3000 + k -> rulolar/olcum/<name>.npy; zincir = that roll through the sesleştirici,
                 seed 3000 + k -> kesitler/olcum/zincir/<name>.wav (20 s, 48 kHz mono)
--asama dinleme  §5: 20 groups (ortak2.listening_groups2), seed 200 + n:
                 zincir (composer roll -> sesleştirici), hibrit_v2 (style only), gercek (the middle-window 5-25 s of
                 the group track) -> kesitler/dinleme/<condition>/gNN.wav, dinleme/gruplar.json;
                 piano check: besteci_piyano (the same composer roll), gercek_piyano (the group track's own roll of the
                 same 20 s), plain-tone sonification -> kesitler/dinleme/<...>_piyano/gNN.wav
ACE environment, project root:
    tools/acestep_env/Scripts/python experiments/iki_asamali_zincir/asama2_besteci/kod/uret.py --asama olcum"""
import argparse
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak2 import (CUT, EXP2, LATENT_FPS, LISTEN2, LISTEN_CLIPS2, MEASURE_CLIPS2, ROLLS, ROLLS2, ROOT, V2, VAE_RATE,  # noqa: E402
                    WINDOW, Log, listening_groups2, measure_tracks, window_start)
from zincir import Besteci, Seslestirici, sonify  # noqa: E402


def check(wav, what):
    if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-3:
        raise SystemExit(f"uret: {what} silent or non-finite")


def real_cut(track, path):
    start = window_start(track) / LATENT_FPS + CUT[0]
    y, _ = librosa.load(path, sr=VAE_RATE, mono=True, offset=start, duration=CUT[1] - CUT[0])
    return y


def real_roll(track):
    start = window_start(track)
    r = np.load(os.path.join(ROLLS, "validation", f"{track}.npy"), mmap_mode="r")[start:start + WINDOW]
    return np.asarray(r, np.float32) / 255.0


def kept(roll):
    return roll[int(CUT[0] * LATENT_FPS):int(CUT[1] * LATENT_FPS)]


class V2Generator:
    def __init__(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("v2_model", os.path.join(V2, "kod", "model.py"))
        self.code = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.code)
        with open(os.path.join(V2, "config.yaml"), encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.model = self.code.LatentDiT(self.cfg["model"], len(self.cfg["styles"]),
                                         self.cfg["data"]["window_frames"]).cuda().eval()
        self.model.load_state_dict(torch.load(os.path.join(V2, "checkpoints", "best.pt"), map_location="cuda",
                                              weights_only=False)["ema"])

    def __call__(self, ses, style, seed):
        s = self.cfg["sample"]
        g = torch.Generator(device="cuda").manual_seed(seed)
        z = self.code.sample(self.model, torch.tensor([self.cfg["styles"].index(style)], device="cuda"),
                             round(s["seconds"] * 25), self.cfg["model"]["latent_channels"], s["steps"],
                             s["cfg_scale"], g)[0]
        return ses.decode_cut(z * ses.std + ses.mean)


def composed(besteci, roll_path, style, seed):
    """The composer roll of (style, seed), saved once as uint8 and always re-read from the file."""
    if not os.path.exists(roll_path):
        roll = besteci.compose(style, seed)
        if not torch.isfinite(roll).all():
            raise SystemExit(f"uret: composer roll {roll_path} non-finite")
        os.makedirs(os.path.dirname(roll_path), exist_ok=True)
        np.save(roll_path, np.round(roll.cpu().numpy() * 255).astype(np.uint8))
    return np.load(roll_path).astype(np.float32) / 255.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["olcum", "dinleme"], required=True)
    p.add_argument("--checkpoint", help="code test only: another composer checkpoint")
    p.add_argument("--cikti", help="code test only: write clips and rolls under this folder")
    p.add_argument("--limit", type=int, help="code test only: first N jobs")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP2, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    styles = cfg["styles"]
    clips = os.path.join(args.cikti, "kesitler") if args.cikti else None
    rolls = os.path.join(args.cikti, "rulolar") if args.cikti else ROLLS2
    besteci = Besteci(cfg, args.checkpoint or os.path.join(EXP2, "checkpoints", "best.pt"))
    ses = Seslestirici()
    if args.asama == "olcum":
        items = measure_tracks(styles)[:args.limit]
        out = os.path.join(os.path.join(clips, "olcum") if clips else MEASURE_CLIPS2, "zincir")
        os.makedirs(out, exist_ok=True)
        new = 0
        for m in items:
            target = os.path.join(out, f"{m['name']}.wav")
            roll = composed(besteci, os.path.join(rolls, "olcum", f"{m['name']}.npy"), m["style"], m["seed"])
            if os.path.exists(target):
                continue
            wav = ses.render(m["style"], torch.from_numpy(roll), m["seed"])
            check(wav, f"zincir {m['name']}")
            sf.write(target, np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
            new += 1
        log(f"uret: olcum zincir {len(items)} clips ({new} new) -> {os.path.relpath(out, EXP2)} "
            f"(besteci step {besteci.step}, seslestirici step {ses.step})")
        return

    groups = listening_groups2(styles)[:args.limit]
    if not args.cikti:
        os.makedirs(LISTEN2, exist_ok=True)
        with open(os.path.join(LISTEN2, "gruplar.json"), "w", encoding="utf-8") as f:
            json.dump(groups, f, indent=2)
    root = os.path.join(clips, "dinleme") if clips else LISTEN_CLIPS2
    for c in ("zincir", "hibrit_v2", "gercek", "besteci_piyano", "gercek_piyano"):
        os.makedirs(os.path.join(root, c), exist_ok=True)
    v2, counts, pcfg = None, {}, cfg["piano"]
    for g in groups:
        roll = composed(besteci, os.path.join(rolls, "dinleme", f"{g['name']}.npy"), g["style"], g["seed"])
        jobs = {"zincir": lambda: ses.render(g["style"], torch.from_numpy(roll), g["seed"]),
                "hibrit_v2": lambda: v2(ses, g["style"], g["seed"]),
                "gercek": lambda: real_cut(g["track_id"], g["path"]),
                "besteci_piyano": lambda: sonify(kept(roll), pcfg),
                "gercek_piyano": lambda: sonify(kept(real_roll(g["track_id"])), pcfg)}
        for c, job in jobs.items():
            target = os.path.join(root, c, f"{g['name']}.wav")
            if os.path.exists(target):
                continue
            if c == "hibrit_v2" and v2 is None:
                v2 = V2Generator()
            wav = job()
            check(wav, f"{c} {g['name']}")
            rate = pcfg["rate"] if c.endswith("_piyano") else VAE_RATE
            sf.write(target, np.clip(wav, -1, 1), rate, subtype="PCM_16")
            counts[c] = counts.get(c, 0) + 1
    log(f"uret: dinleme {len(groups)} groups, new clips {counts} -> {os.path.relpath(root, EXP2)} "
        f"(besteci step {besteci.step}, seslestirici step {ses.step})")


if __name__ == "__main__":
    main()
