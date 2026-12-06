"""Vocos vocoder (Siuzdak, 2023), trained from scratch on our 128-band log-mel (dB) features.

Generator: ConvNeXt backbone on mel frames -> STFT magnitude and phase -> inverse STFT, so the output
keeps the mel hop (256) and needs no upsampling layers. Discriminators: multi-period (HiFi-GAN) and
multi-resolution spectrogram (UnivNet/Vocos). Losses as in Vocos: hinge GAN, feature matching, L1 on
log mel magnitude.
"""
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class MelFeatures(nn.Module):
    """Torch copy of preprocess.log_mel (librosa melspectrogram + power_to_db + floor), on the GPU."""

    def __init__(self, audio):
        super().__init__()
        self.n_fft, self.hop, self.win = audio["n_fft"], audio["hop_length"], audio["win_length"]
        self.floor = audio["db_floor"]
        basis = librosa.filters.mel(sr=audio["sample_rate"], n_fft=self.n_fft, n_mels=audio["n_mels"],
                                    fmin=audio["fmin"], fmax=audio["fmax"])
        self.register_buffer("basis", torch.from_numpy(basis).float(), persistent=False)
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)

    def power(self, wav):
        spec = torch.stft(F.pad(wav.float(), (self.n_fft // 2, self.n_fft // 2)), self.n_fft, self.hop, self.win,
                          self.window, center=False, return_complex=True)
        return self.basis @ spec.abs().pow(2)

    def forward(self, wav):
        return (10 * torch.log10(self.power(wav).clamp(min=1e-10))).clamp(min=self.floor)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, hidden, scale):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1, self.pw2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.full((dim,), scale))

    def forward(self, x):
        y = self.dwconv(x).transpose(1, 2)
        y = self.pw2(F.gelu(self.pw1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)


class Vocos(nn.Module):
    def __init__(self, cfg, audio):
        super().__init__()
        dim, layers = cfg["dim"], cfg["layers"]
        self.embed = nn.Conv1d(audio["n_mels"], dim, 7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(ConvNeXtBlock(dim, cfg["hidden"], 1 / layers) for _ in range(layers))
        self.final = nn.LayerNorm(dim, eps=1e-6)
        self.n_fft, self.hop = audio["n_fft"], audio["hop_length"]
        self.head = nn.Linear(dim, self.n_fft + 2)
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, mel):
        """mel: [B, n_mels, T] band-normalised log-mel -> wav [B, (T - 1) * hop]."""
        x = self.embed(mel)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = self.head(self.final(x.transpose(1, 2))).float().transpose(1, 2)
        mag, phase = x.chunk(2, dim=1)
        spec = torch.exp(mag).clamp(max=1e2) * torch.exp(1j * phase)
        return torch.istft(spec, self.n_fft, self.hop, self.n_fft, self.window, center=True)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        chans = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (3 if i < 4 else 1, 1), padding=(2, 0)))
                                   for i, (a, b) in enumerate(zip(chans[:-1], chans[1:])))
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, x):
        b, t = x.shape
        if t % self.period:
            x = F.pad(x, (0, self.period - t % self.period), mode="reflect")
        x = x.view(b, 1, -1, self.period)
        feats = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1), feats


class ResolutionDiscriminator(nn.Module):
    def __init__(self, n_fft, hop, channels=32):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, channels, (7, 5), padding=(3, 2))),
            weight_norm(nn.Conv2d(channels, channels, (5, 3), (2, 1), padding=(2, 1))),
            weight_norm(nn.Conv2d(channels, channels, (5, 3), (2, 1), padding=(2, 1))),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), (2, 1), padding=1)),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=1))])
        self.post = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=1))

    def forward(self, x):
        spec = torch.stft(x.float(), self.n_fft, self.hop, self.n_fft, self.window, return_complex=True).abs()
        x = spec.unsqueeze(1)
        feats = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1), feats


class Discriminators(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((1024, 256), (2048, 512), (512, 128))):
        super().__init__()
        self.mpd = nn.ModuleList(PeriodDiscriminator(p) for p in periods)
        self.mrd = nn.ModuleList(ResolutionDiscriminator(n, h) for n, h in resolutions)

    def forward(self, x):
        return [d(x) for d in self.mpd], [d(x) for d in self.mrd]


def hinge_d(real, fake):
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for (r, _), (f, _) in zip(real, fake)) / len(real)


def hinge_g(fake):
    return sum(F.relu(1 - f).mean() for f, _ in fake) / len(fake)


def feature_matching(real, fake):
    return sum(F.l1_loss(b, a.detach()) for (_, fr), (_, ff) in zip(real, fake) for a, b in zip(fr, ff)) / len(real)
