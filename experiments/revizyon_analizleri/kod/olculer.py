"""Note-following scores and melody measures of 20 s piano rolls."""
import numpy as np
from ortak_r import FPS, LOW, THR, runs

MEASURES = ("note_density", "polyphony", "note_length", "step_share", "octave_leap_share", "mean_interval",
            "contour_change", "key_fit", "pitch_class_entropy", "rhythm_regularity", "motif_excess")
SCALES = np.array([[(p - t) % 12 in (0, 2, 4, 5, 7, 9, 11) for p in range(12)] for t in range(12)], float)


def follow(got, target):
    """Precision, recall and F1 of notes (onset within 50 ms, same pitch, offsets ignored) and of (frame, key) cells."""
    import mir_eval
    a, b = got > THR, target > THR
    tp = float((a & b).sum())
    fp_, fr = tp / max(a.sum(), 1), tp / max(b.sum(), 1)
    ea, eb = runs(got), runs(target)
    r = {"frame_p": fp_, "frame_r": fr, "frame_f": 2 * tp / max(a.sum() + b.sum(), 1), "note_p": 0., "note_r": 0., "note_f": 0.}
    if ea and eb:
        iv = lambda e: np.array([[s / FPS, t / FPS] for s, t, _ in e])  # noqa: E731
        hz = lambda e: 440.0 * 2 ** ((np.array([k for _, _, k in e]) + LOW - 69) / 12)  # noqa: E731
        p, q, f, _ = mir_eval.transcription.precision_recall_f1_overlap(iv(eb), hz(eb), iv(ea), hz(ea),
                                                                         onset_tolerance=0.05, offset_ratio=None)
        r.update(note_p=p, note_r=q, note_f=f)
    return r


def skyline(ev, frames=500):
    """Top voice: the highest sounding key per frame, as runs of at least 2 frames -> (onset frame, key)."""
    top = np.full(frames, -1)
    for a, b, k in ev:
        top[a:b] = np.maximum(top[a:b], k)
    e = np.flatnonzero(np.diff(top)) + 1
    s = np.r_[0, e]
    t = np.r_[e, frames]
    return [(int(a), int(top[a])) for a, b in zip(s, t) if top[a] >= 0 and b - a >= 2]


def ngram_share(iv, n=3):
    g = [tuple(iv[i:i + n]) for i in range(len(iv) - n + 1)]
    g = [x for x in g if any(x)]
    if not g:
        return np.nan
    from collections import Counter
    c = Counter(g)
    return sum(v for v in c.values() if v > 1) / len(g)


def melody(ev, rng, frames=500):
    """MEASURES of a list of (onset frame, end frame, key) events; nan where undefined."""
    out = dict.fromkeys(MEASURES, np.nan)
    out["note_density"] = len(ev) / (frames / FPS)
    if len(ev) < 5:
        return out
    act = np.zeros((frames, 88), bool)
    for a, b, k in ev:
        act[a:b, k] = True
    n = act.sum(1)
    out["polyphony"] = n[n > 0].mean()
    out["note_length"] = float(np.median([b - a for a, b, _ in ev])) / FPS
    pc = np.bincount((np.arange(88) + LOW) % 12, act.sum(0), 12)
    pc = pc / pc.sum()
    out["key_fit"] = (SCALES @ pc).max()
    out["pitch_class_entropy"] = -(pc[pc > 0] * np.log2(pc[pc > 0])).sum()
    on = np.bincount([a for a, _, _ in ev], minlength=frames)[:frames].astype(float)
    on = np.convolve(on, [0.5, 1, 0.5], "same")
    on -= on.mean()
    ac = np.correlate(on, on, "full")[frames - 1:]
    if ac[0] > 0:
        out["rhythm_regularity"] = max(ac[l] / ac[0] * frames / (frames - l) for l in range(6, 51))  # 0.24-2 s
    sky = skyline(ev, frames)
    iv = np.diff([k for _, k in sky])
    nz = iv[iv != 0]
    if len(nz) >= 8:
        out["step_share"] = float((abs(nz) <= 2).mean())
        out["octave_leap_share"] = float((abs(nz) > 12).mean())
        out["mean_interval"] = float(abs(nz).mean())
        out["contour_change"] = float((np.sign(nz[1:]) != np.sign(nz[:-1])).mean())
        out["motif_excess"] = ngram_share(iv.tolist()) - np.mean([ngram_share(rng.permutation(iv).tolist()) for _ in range(5)])
    return out
