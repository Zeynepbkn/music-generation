"""Audio-level measures of melody, shared by the harmonic/percussive experiment and the Transformer diagnostics.

The sound is split with HPSS into a harmonic part (melody, chords) and a percussive part (drums, hits). Checked by ear
in experiments/harmonik_vurmali_olcum_transformer_main: pitch_change and chroma_clarity follow the "melody is audible"
rating and quiet_fraction goes against it; harmonic_ratio and flatness did not follow any rating."""
import librosa
import numpy as np

# the settings of experiments/harmonik_vurmali_olcum_transformer_main, where the measures were checked by ear
DEFAULTS = {"hpss": {"margin": 1.0, "n_fft": 2048, "hop_length": 512}, "quiet_db": -30, "pitch_change_seconds": 0.5}
MELODY = ("pitch_change", "chroma_clarity", "quiet_fraction")


def split(wav, cfg=DEFAULTS):
    h = cfg["hpss"]
    return librosa.effects.hpss(wav, margin=h["margin"], n_fft=h["n_fft"], hop_length=h["hop_length"])


def measure(wav, rate, cfg=DEFAULTS):
    """Share of energy in the harmonic part, how clearly the harmonic part names pitch classes, how much those pitch
    classes move, how noise-like the sound is, and how much of the clip is quiet. -> (measures, harmonic, percussive)

    A frame is quiet when its RMS is more than quiet_db below the clip's 95th percentile; clarity and flatness skip quiet
    frames. pitch_change: the chroma of the harmonic part averaged over blocks of pitch_change_seconds, and the mean
    change of that pitch-class distribution from one block to the next (total variation: 0 = the same notes throughout,
    1 = entirely new notes). A drone or hum keeps it low even when its chroma is clear; mostly quiet blocks are skipped.
    Every measure is independent of the clip's level."""
    harmonic, percussive = split(wav, cfg)
    n_fft, hop = cfg["hpss"]["n_fft"], cfg["hpss"]["hop_length"]
    db = 20 * np.log10(librosa.feature.rms(y=wav, frame_length=n_fft, hop_length=hop)[0] + 1e-9)
    loud = db - np.percentile(db, 95) >= cfg["quiet_db"]
    chroma = librosa.feature.chroma_stft(y=harmonic, sr=rate, n_fft=n_fft, hop_length=hop)
    p = chroma / np.maximum(chroma.sum(axis=0, keepdims=True), 1e-9)
    clarity = 1 + (p * np.log(np.maximum(p, 1e-12))).sum(axis=0) / np.log(12)
    size = max(1, round(cfg["pitch_change_seconds"] * rate / hop))
    blocks = [p[:, i:i + size][:, loud[i:i + size]].mean(axis=1) for i in range(0, p.shape[1] - size + 1, size)
              if loud[i:i + size].mean() > 0.5]
    blocks = np.array([b / max(b.sum(), 1e-9) for b in blocks])
    change = float(np.abs(np.diff(blocks, axis=0)).sum(axis=1).mean() / 2) if len(blocks) > 1 else 0.0
    flatness = librosa.feature.spectral_flatness(y=wav, n_fft=n_fft, hop_length=hop)[0]
    energy_h, energy_p = float((harmonic ** 2).sum()), float((percussive ** 2).sum())
    return {"harmonic_ratio": energy_h / max(energy_h + energy_p, 1e-12),
            "chroma_clarity": float(clarity[loud].mean()), "pitch_change": change, "flatness": float(flatness[loud].mean()),
            "quiet_fraction": float(1 - loud.mean())}, harmonic, percussive


BRIGHTNESS = ("centroid_hz", "rolloff_hz", "zcr")


def brightness(wav, rate, cfg=DEFAULTS, rolloff=0.85):
    """How bright or muffled a clip is, over its non-quiet frames: spectral centroid (Hz), the frequency below which
    `rolloff` of the spectral energy lies (Hz), and zero-crossing rate (crossings per sample; rises with hiss and noise).
    Muffled sound has a lower centroid and roll-off."""
    n_fft, hop = cfg["hpss"]["n_fft"], cfg["hpss"]["hop_length"]
    db = 20 * np.log10(librosa.feature.rms(y=wav, frame_length=n_fft, hop_length=hop)[0] + 1e-9)
    loud = db - np.percentile(db, 95) >= cfg["quiet_db"]
    spec = np.abs(librosa.stft(wav, n_fft=n_fft, hop_length=hop))
    centroid = librosa.feature.spectral_centroid(S=spec, sr=rate)[0]
    roll = librosa.feature.spectral_rolloff(S=spec, sr=rate, roll_percent=rolloff)[0]
    zcr = librosa.feature.zero_crossing_rate(wav, frame_length=n_fft, hop_length=hop)[0]
    n = min(len(loud), len(centroid), len(zcr))
    loud = loud[:n]
    return {"centroid_hz": float(centroid[:n][loud].mean()), "rolloff_hz": float(roll[:n][loud].mean()),
            "zcr": float(zcr[:n][loud].mean())}
