"""The chain parts of asama2_besteci (on_kayit §2, §4): the composer (RollDiT EMA) and the frozen stage-1
sesleştirici + ACE VAE, plus the plain-tone sonification of a roll for the piano check. ACE environment for the
model parts; the sonification is numpy only."""
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak2 import A1, A1_CONFIG, CUT, LATENTS, ROOT, VAE_DIR, VAE_RATE, WINDOW  # noqa: E402
from besteci_model import RollDiT, sample, to_roll  # noqa: E402
from model import NoteDiT, sample as render_sample  # noqa: E402  (asama1_seslestirici/kod/model.py)

KEYS_LOW = 21  # MIDI note of the first of the 88 roll columns


def load_stats(path, device):
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    return torch.tensor(s["mean"], device=device), torch.tensor(s["std"], device=device)


class Besteci:
    def __init__(self, cfg, checkpoint, device="cuda"):
        self.cfg, self.device = cfg, device
        self.styles = cfg["styles"]
        self.mean, self.std = load_stats(os.path.join(ROOT, cfg["data"]["stats"]), device)
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        self.step = state["step"]
        self.model = RollDiT(cfg["model"], len(self.styles), cfg["data"]["window_frames"]).to(device).eval()
        self.model.load_state_dict(state["ema"])

    def compose(self, style, seed, model=None):
        """(750, 88) float roll in [0, 1] for style name `style`."""
        s = self.cfg["sample"]
        g = torch.Generator(device=self.device).manual_seed(seed)
        x = sample(model or self.model, torch.tensor([self.styles.index(style)], device=self.device),
                   self.cfg["data"]["window_frames"], s["steps"], s["cfg_scale"], g)
        return to_roll(x, self.mean, self.std)[0]


class Seslestirici:
    """Frozen asama1 sesleştirici (EMA best.pt) and the ACE VAE, with asama1's own sampling settings."""

    def __init__(self, device="cuda"):
        from diffusers import AutoencoderOobleck
        with open(A1_CONFIG, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        with open(os.path.join(LATENTS, "istatistik.json"), encoding="utf-8") as f:
            stats = json.load(f)
        self.device, self.styles = device, self.cfg["styles"]
        self.vae = AutoencoderOobleck.from_pretrained(VAE_DIR).to(device).eval()
        self.mean = torch.tensor(stats["mean"], device=device)
        self.std = torch.tensor(stats["std"], device=device)
        state = torch.load(os.path.join(A1, "checkpoints", "best.pt"), map_location=device, weights_only=False)
        self.step = state["step"]
        self.model = NoteDiT(self.cfg["model"], len(self.styles), self.cfg["data"]["window_frames"]).to(device).eval()
        self.model.load_state_dict(state["ema"])

    def decode_cut(self, z):
        """denormalised latents (n, 64) -> mono 48 kHz, the kept CUT seconds."""
        with torch.no_grad():
            wav = self.vae.decode(z.T[None].float()).sample[0].float().cpu().numpy().mean(axis=0)
        return wav[int(CUT[0] * VAE_RATE):int(CUT[1] * VAE_RATE)]

    def render(self, style, roll, seed):
        """roll (750, 88) in [0, 1] -> 20 s mono 48 kHz."""
        s = self.cfg["sample"]
        g = torch.Generator(device=self.device).manual_seed(seed)
        z = render_sample(self.model, torch.tensor([self.styles.index(style)], device=self.device),
                          roll[None].float().to(self.device), self.cfg["model"]["latent_channels"], s["steps"],
                          s["cfg_scale"], g)[0]
        return self.decode_cut(z * self.std + self.mean)

    def noise_cut(self, seed):
        g = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn(1, WINDOW, self.cfg["model"]["latent_channels"], device=self.device, generator=g)[0]
        return np.nan_to_num(self.decode_cut(z * self.std + self.mean))


def roll_events(roll, threshold, min_frames, fps=25):
    """Note events of a (frames, 88) roll in [0, 1]: runs above `threshold` of at least `min_frames` frames."""
    events = []
    active = np.asarray(roll) > threshold
    for k in range(active.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[False, active[:, k], False].astype(np.int8)))
        for first, end in zip(edges[::2], edges[1::2]):
            if end - first >= min_frames:
                events.append({"start": first / fps, "end": end / fps, "midi": KEYS_LOW + k})
    return events


def sonify(roll, pcfg):
    """Plain fixed-timbre sonification (src/data/note_extraction.synthesize, the tone of the earlier note checks),
    peak-normalised to 0.9."""
    sys.path.insert(0, ROOT)
    from src.data.note_extraction import synthesize
    frames = len(roll)
    wav = synthesize(roll_events(roll, pcfg["threshold"], pcfg["min_frames"]), int(frames / 25 * pcfg["rate"]),
                     pcfg["rate"])
    peak = float(np.abs(wav).max())
    return wav * (0.9 / peak) if peak > 0 else wav
