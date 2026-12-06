"""Monophonic pYIN candidate notes for human review, never automatic ground-truth labels."""
import os
from pathlib import Path

_cache = Path(__file__).resolve().parents[2]/'data/cache/numba'
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR', str(_cache))

import librosa
import numpy as np
from scipy.ndimage import median_filter

RATE = 11025
HOP = 128
FRAME = 1024
MIN_VOICING = .7  # voicing probability, NOT a probability of correct melody
MIN_NOTE_SECONDS = .07


def note_name(midi):
    return ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')[midi % 12]+str(midi//12-1)


def events_from_pitch(f0, voiced, voiced_prob, duration, hop=HOP, rate=RATE):
    valid = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (np.asarray(voiced_prob) >= MIN_VOICING)
    midi = np.full(len(f0), -1, dtype=np.int16)
    midi[valid] = np.rint(69+12*np.log2(np.asarray(f0)[valid]/440.)).astype(np.int16)
    # Smooth only within voiced runs; do not turn an uncertain region into a guessed note.
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for first, end in zip(edges[::2], edges[1::2]):
        midi[first:end] = median_filter(midi[first:end], size=3, mode='nearest')
    edges = np.r_[0, np.flatnonzero(np.diff(midi))+1, len(midi)]
    events = []
    for first, end in zip(edges[:-1], edges[1:]):
        pitch = int(midi[first])
        start = max(0., (first-.5)*hop/rate)
        stop = min(duration, (end-.5)*hop/rate)
        if pitch < 0 or stop-start < MIN_NOTE_SECONDS:
            continue
        events.append(dict(start=round(start, 6), end=round(stop, 6), midi=pitch, note=note_name(pitch),
                           voicing_probability=float(np.mean(voiced_prob[first:end]))))
    return events, midi


def extract(wave, rate):
    mono = librosa.resample(wave.astype(np.float32), orig_sr=rate, target_sr=RATE, res_type='soxr_hq')
    f0, voiced, probability = librosa.pyin(mono, sr=RATE, fmin=float(librosa.note_to_hz('C2')),
        fmax=float(librosa.note_to_hz('C7')), frame_length=FRAME, hop_length=HOP, resolution=.2,
        center=True, pad_mode='constant')
    events, midi = events_from_pitch(f0, voiced, probability, len(wave)/rate)
    return events, dict(f0=f0, voiced=voiced, voicing_probability=probability, midi=midi,
                        times=np.arange(len(f0))*HOP/RATE)


def synthesize(events, samples, rate):
    """Simple tone sonification of the extracted events; not a learned sound generator."""
    wave = np.zeros(samples, dtype=np.float32)
    for event in events:
        first, end = round(event['start']*rate), min(samples, round(event['end']*rate))
        n = end-first
        if n <= 0:
            continue
        t = np.arange(n)/rate
        freq = 440*2**((event['midi']-69)/12)
        tone = np.sin(2*np.pi*freq*t)+.2*np.sin(4*np.pi*freq*t)+.08*np.sin(6*np.pi*freq*t)
        ramp = min(n//2, round(.012*rate))
        envelope = np.ones(n)
        if ramp:
            envelope[:ramp] = np.linspace(0, 1, ramp)
            envelope[-ramp:] = np.linspace(1, 0, ramp)
        wave[first:end] += (.2*tone*envelope).astype(np.float32)
    return wave
