"""Aligned waveform chroma for the guided-Transformer pilot; not melody transcription."""
import os
from pathlib import Path

_cache = Path(__file__).resolve().parents[2] / 'data/cache/numba'
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR', str(_cache))

import numpy as np
from scipy.fft import rfft
from scipy.signal import get_window

N_FFT = 4096
STRIDE = 4
FEATURES = 13  # C..B pitch-class proportions plus activity


def chroma_guide(wave, audio):
    import librosa
    hop, rate = audio['hop_length'], audio['sample_rate']
    bank = librosa.filters.chroma(sr=rate, n_fft=N_FFT, tuning=0).astype(np.float32)
    freq = np.fft.rfftfreq(N_FFT, 1 / rate)
    bank[:, (freq < 65.4) | (freq > 2093.)] = 0
    padded = np.pad(wave, (N_FFT // 2, N_FFT // 2))
    windows = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::hop]
    hann = get_window('hann', N_FFT, fftbins=True).astype(np.float32)
    values, energy = [], []
    for first in range(0, len(windows), 256):
        power = np.abs(rfft(windows[first:first + 256] * hann, workers=1)) ** 2
        chroma = power @ bank.T
        energy.append(chroma.sum(axis=1))
        values.append(chroma)
    chroma, energy = np.concatenate(values), np.concatenate(energy)
    active = energy > max(float(energy.max()) * 1e-6, 1e-10)
    chroma /= np.maximum(chroma.sum(axis=1, keepdims=True), 1e-10)
    chroma[~active] = 0
    usable = len(chroma) // STRIDE * STRIDE
    pooled = chroma[:usable].reshape(-1, STRIDE, 12).mean(axis=1)
    pooled /= np.maximum(pooled.sum(axis=1, keepdims=True), 1e-10)
    activity = active[:usable].reshape(-1, STRIDE).mean(axis=1, keepdims=True)
    return np.concatenate((pooled, activity), axis=1).astype(np.float32)


def check_mel_alignment(wave, mel, audio):
    """Check 7 frame locations against the stored mel, including the trimmed boundaries."""
    import librosa
    n_fft, hop = audio['n_fft'], audio['hop_length']
    if mel.shape[1] != 1 + len(wave) // hop:
        raise ValueError('clean waveform and cached mel have different frame counts')
    frame_ids = np.linspace(0, mel.shape[1] - 1, 7).astype(int)
    padded = np.pad(wave, (n_fft // 2, n_fft // 2))
    windows = padded[frame_ids[:, None] * hop + np.arange(n_fft)[None]]
    hann = get_window('hann', n_fft, fftbins=True).astype(np.float32)
    power = np.abs(rfft(windows * hann, workers=1)) ** 2
    bank = librosa.filters.mel(sr=audio['sample_rate'], n_fft=n_fft, n_mels=audio['n_mels'],
                              fmin=audio['fmin'], fmax=audio['fmax'])
    predicted = np.maximum(10 * np.log10(np.maximum(power @ bank.T, 1e-10)), audio['db_floor'])
    error = float(np.max(np.abs(predicted - np.asarray(mel[:, frame_ids], dtype=np.float32).T)))
    if error > 0.2:
        raise ValueError(f'waveform/mel alignment check failed: {error:.4f} dB')
    return error


def guide_window(guide, start_column, input_columns, levels):
    """Memory covers target frame indices start-(Q-1) .. start+W-1.

    Output at input column j predicts target column j+1, i.e. frame start+j-k at level k.
    Known future chroma is an explicit condition; future acoustic target tokens are never supplied.
    """
    indices = start_column - levels + 1 + np.arange(input_columns + levels - 1)
    valid = (indices >= 0) & (indices < len(guide))
    out = np.zeros((len(indices), FEATURES), dtype=np.float32)
    out[valid] = guide[indices[valid]]
    return out, valid
