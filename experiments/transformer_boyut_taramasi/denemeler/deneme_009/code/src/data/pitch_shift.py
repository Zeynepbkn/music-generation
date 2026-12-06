"""Whole-semitone pitch shifting for the train-only augmentation (experiments/transformer_style10_ton_kaydirma).

Two tools, compared in the experiment's gate (src/eval/pitch_shift_check.py):
  librosa     phase vocoder + soxr resampling; no install, but it can smear drum transients
  rubberband  Rubber Band R3 engine (--fine) through pyrubberband; keeps transients. Needs the rubberband command line
              tool: tools/rubberband/ (not in git) is put on PATH automatically when it is there.
The output always has the input's length, so shifted mels and tokens line up frame for frame with the originals.
Tracks are shifted at their source sample rate (load_clean_shifts), not after resampling to 22,050 Hz.
"""
import glob
import os
import shutil
import warnings

import librosa
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS = ("librosa", "rubberband")


def _rubberband_on_path():
    if shutil.which("rubberband") is None:
        for folder in sorted(glob.glob(os.path.join(ROOT, "tools", "rubberband", "*"))):
            if os.path.isfile(os.path.join(folder, "rubberband.exe")) or os.path.isfile(os.path.join(folder, "rubberband")):
                os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")
                break
    if shutil.which("rubberband") is None:
        raise RuntimeError("rubberband command line tool not found: put it on PATH or under tools/rubberband/")


def shift(audio, sr, semitones, tool):
    """audio (samples,) float32 -> the same audio `semitones` (a non-zero whole number) higher, same length."""
    if semitones != int(semitones) or semitones == 0:
        raise ValueError(f"semitones must be a non-zero whole number, got {semitones}")
    if tool == "librosa":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            out = librosa.effects.pitch_shift(audio, sr=sr, n_steps=int(semitones), res_type="soxr_hq")
    elif tool == "rubberband":
        _rubberband_on_path()
        import pyrubberband
        out = pyrubberband.pitch_shift(audio, sr, int(semitones), rbargs={"--fine": ""})
    else:
        raise ValueError(f"unknown tool {tool!r}, expected one of {TOOLS}")
    out = np.asarray(out, dtype=np.float32).reshape(-1)
    if len(out) >= len(audio):
        return out[:len(audio)]
    return np.pad(out, (0, len(audio) - len(out)))


def load_clean_shifts(path, cfg, shifts, tool):
    """preprocess.load_clean for shifted copies -> ({k: cleaned audio}, unshifted cleaned audio).

    The shift runs at the SOURCE sample rate, before resampling to cfg["sample_rate"]: shifting down after resampling
    leaves the band between (11025 Hz * 2^(k/12)) and 11025 Hz empty, a dull sound the real data never has (measured in
    the gate, on_kontrol_pm2: top-band level -36 -> -65 dB for lofi at k = -2). The silence-trim intervals come from
    the unshifted audio, so every copy has exactly the length of the cached mel; each copy is then loudness-normalised
    to the target on its own, as load_clean does.
    """
    import pyloudnorm
    import soundfile as sf
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    target = cfg["sample_rate"]

    def resample(y):
        return y if rate == target else librosa.resample(y, orig_sr=rate, target_sr=target, res_type="soxr_hq")

    base = resample(mono)
    intervals = librosa.effects.split(base, top_db=cfg["silence_top_db"], frame_length=cfg["n_fft"],
                                      hop_length=cfg["hop_length"])
    if len(intervals) == 0:
        raise ValueError("no audio above the silence threshold")

    def clean(y):
        y = np.concatenate([y[a:b] for a, b in intervals])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lufs = float(pyloudnorm.Meter(target).integrated_loudness(y.astype(np.float64)))
        if not np.isfinite(lufs):
            raise ValueError(f"invalid loudness {lufs}")
        y = y * 10 ** ((cfg["target_lufs"] - lufs) / 20)
        peak = float(np.abs(y).max())
        return (y * cfg["max_peak"] / peak if peak > cfg["max_peak"] else y).astype(np.float32)

    out = {}
    for k in shifts:
        moved = resample(shift(mono, rate, k, tool))
        moved = moved[:len(base)] if len(moved) >= len(base) else np.pad(moved, (0, len(base) - len(moved)))
        out[k] = clean(moved)
    return out, clean(base)


def mel_f16(audio, audio_cfg):
    """The cached-mel recipe of src/data/preprocess.py: log-mel in dB, stored as float16."""
    from src.data.preprocess import log_mel
    return log_mel(audio, audio_cfg).astype(np.float16).astype(np.float32)
