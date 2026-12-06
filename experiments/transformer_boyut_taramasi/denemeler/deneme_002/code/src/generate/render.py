"""Turn token frames into mels with the VQ-VAE decoder or the flow renderer, in crossfaded training-length windows."""
import librosa
import numpy as np
import torch

from src.data.export_tokens import window_starts
from src.experiments import resolve_checkpoint
from src.models.renderer import MelFlowUNet, codebooks_from, heun_sample
from src.models.vqvae import VQVAE


class TokenRenderer:
    """Both systems of the comparison, sharing the frozen VQ-VAE codebooks."""

    def __init__(self, renderer_checkpoint, device, batch=8):
        state = torch.load(resolve_checkpoint(renderer_checkpoint), map_location="cpu", weights_only=False)
        cfg = state["config"]
        vq_state = torch.load(resolve_checkpoint(cfg["vqvae_checkpoint"]), map_location="cpu", weights_only=False)
        self.vqvae = VQVAE(vq_state["config"]["model"]).to(device).eval()
        self.vqvae.load_state_dict(vq_state["model"])
        self.flow = MelFlowUNet(cfg["model"], codebooks_from(vq_state["model"])).to(device).eval()
        self.flow.load_state_dict(state["ema"])
        stats = np.load(cfg["data"]["stats_path"])
        self.mean, self.std = float(stats["mean"]), float(stats["std"])
        self.band_mean, self.band_std = stats["band_mean"][:, None], stats["band_std"][:, None]
        self.stride = cfg["data"]["token_stride"]
        self.window = cfg["data"]["segment_frames"] // self.stride
        self.steps, self.device, self.batch = cfg["train"]["sample_steps"], device, batch

    @torch.no_grad()
    def _decoder(self, tokens):
        levels = torch.arange(tokens.shape[1], device=self.device)[None, :, None]
        quantised = self.flow.tokens.codebooks[levels, tokens].sum(dim=1).permute(0, 2, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mel = self.vqvae.decoder(quantised)
        return mel.float().cpu().numpy() * self.std + self.mean

    @torch.no_grad()
    def _renderer(self, tokens, first, seed):
        shape = (tokens.shape[0], self.band_mean.shape[0], tokens.shape[-1] * self.stride)
        noise = torch.stack([torch.randn(shape[1:], device=self.device, generator=torch.Generator(device=self.device)
                                         .manual_seed(seed * 100003 + first + i)) for i in range(shape[0])])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mel = heun_sample(self.flow, tokens, self.steps, noise)
        return mel.float().cpu().numpy() * self.band_std + self.band_mean

    def render(self, tokens, system, overlap=27, seed=0):
        """tokens (Q, T) on the device -> mel in dB (n_mels, T * stride)."""
        total = tokens.shape[-1]
        if total < self.window:
            raise ValueError(f"need at least {self.window} token frames, got {total}")
        starts = window_starts(total, self.window, self.window - overlap)
        frames = self.window * self.stride
        fade = np.linspace(0, 1, overlap * self.stride + 2)[1:-1]
        out, weight = np.zeros((self.band_mean.shape[0], total * self.stride)), np.zeros(total * self.stride)
        for i in range(0, len(starts), self.batch):
            group = starts[i:i + self.batch]
            chunk = torch.stack([tokens[:, s:s + self.window] for s in group])
            mels = self._decoder(chunk) if system == "decoder" else self._renderer(chunk, i, seed)
            for start, mel in zip(group, mels):
                w = np.ones(frames)
                if start > 0:
                    w[:len(fade)] = fade
                if start + self.window < total:
                    w[-len(fade):] = fade[::-1]
                out[:, start * self.stride:start * self.stride + frames] += mel * w
                weight[start * self.stride:start * self.stride + frames] += w
        return out / weight


VOCOS_CHECKPOINT = "experiments/vocos_main/checkpoints/best.pt"


class VocosVocoder:
    """The trained Vocos vocoder (experiments/vocos_main): dB log-mel -> waveform, in place of Griffin-Lim.
    Chosen over Griffin-Lim in a blind listening test (25 / 12 / 3 of 40 validation clips, 8 November 2026)."""

    def __init__(self, checkpoint=VOCOS_CHECKPOINT, device="cuda"):
        from src.models.vocos import Vocos
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = Vocos(state["config"]["model"], state["audio"]).to(device).eval()
        self.model.load_state_dict(state["gen"])
        self.band_mean, self.band_std = state["band_mean"].to(device), state["band_std"].to(device)
        self.floor, self.device = state["audio"]["db_floor"], device

    @torch.no_grad()
    def __call__(self, mel_db):
        mel = torch.from_numpy(np.asarray(mel_db, dtype=np.float32)).to(self.device).clamp(min=self.floor)
        wav = self.model(((mel - self.band_mean) / self.band_std)[None])[0]
        return np.clip(wav.float().cpu().numpy(), -1, 1)


def to_audio(mel_db, audio, vocoder=None, iters=64):
    """Vocos when a vocoder is given, otherwise Griffin-Lim with `iters` iterations."""
    return vocoder(mel_db) if vocoder is not None else mel_to_audio(mel_db, audio, iters)


def mel_to_audio(mel_db, audio, iters):
    wav = librosa.feature.inverse.mel_to_audio(
        librosa.db_to_power(mel_db), sr=audio["sample_rate"], n_fft=audio["n_fft"], hop_length=audio["hop_length"],
        win_length=audio["win_length"], fmin=audio["fmin"], fmax=audio["fmax"], power=2.0, n_iter=iters)
    return np.clip(wav, -1, 1)
