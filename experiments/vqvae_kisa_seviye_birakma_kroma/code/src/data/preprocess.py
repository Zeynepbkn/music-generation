"""Convert manifest tracks to cleaned mono audio and cache raw log-mel spectrograms in dB.

Per-dataset mean/std normalisation is left to the training stage, which computes it on the
train split only. The run is resumable: tracks with a cached mel keep their report row.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import concurrent.futures as cf
import csv
import time
import warnings

import librosa
import numpy as np
import pyloudnorm
import soundfile as sf
import yaml

REPORT_FIELDS = ["track_id", "status", "detail", "raw_s", "clean_s", "source_rate", "lufs_before", "peak_limited",
                 "mel_frames", "mel_db_mean"]


def load_clean(path, cfg):
    """Return mono, resampled, silence-trimmed, loudness-normalised audio and its stats."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    raw_s = len(mono) / rate
    if rate != cfg["sample_rate"]:
        mono = librosa.resample(mono, orig_sr=rate, target_sr=cfg["sample_rate"], res_type="soxr_hq")
    intervals = librosa.effects.split(mono, top_db=cfg["silence_top_db"], frame_length=cfg["n_fft"],
                                      hop_length=cfg["hop_length"])
    if len(intervals) == 0:
        raise ValueError("no audio above the silence threshold")
    clean = np.concatenate([mono[a:b] for a, b in intervals])
    clean_s = len(clean) / cfg["sample_rate"]
    if clean_s < cfg["min_duration_s"]:
        return None, {"raw_s": raw_s, "clean_s": clean_s, "source_rate": rate}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lufs = float(pyloudnorm.Meter(cfg["sample_rate"]).integrated_loudness(clean.astype(np.float64)))
    if not np.isfinite(lufs):
        raise ValueError(f"invalid loudness {lufs}")
    clean = clean * 10 ** ((cfg["target_lufs"] - lufs) / 20)
    peak = float(np.abs(clean).max())
    limited = peak > cfg["max_peak"]
    if limited:
        clean = clean * cfg["max_peak"] / peak
    return clean.astype(np.float32), {"raw_s": raw_s, "clean_s": clean_s, "source_rate": rate, "lufs_before": lufs,
                                      "peak_limited": int(limited)}


def log_mel(audio, cfg):
    mel = librosa.feature.melspectrogram(y=audio, sr=cfg["sample_rate"], n_fft=cfg["n_fft"],
                                         hop_length=cfg["hop_length"], win_length=cfg["win_length"],
                                         n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"], power=2.0)
    return np.maximum(librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None), cfg["db_floor"])


def process(row, cfg):
    out = os.path.join(cfg["mel_dir"], f"{row['track_id']}.npy")
    result = {"track_id": row["track_id"], "status": "ok", "detail": ""}
    try:
        clean, stats = load_clean(row["path"], cfg)
        result.update(stats)
        if clean is None:
            result.update(status="too_short", detail=f"{stats['clean_s']:.1f}s after trimming")
            return result
        mel = log_mel(clean, cfg)
        tmp = f"{out}.tmp.npy"
        np.save(tmp, mel.astype(np.float16))
        os.replace(tmp, out)
        result.update(mel_frames=mel.shape[1], mel_db_mean=round(float(mel.mean()), 2))
    except Exception as e:  # one unreadable file must not stop the batch; it is reported instead
        result.update(status="failed", detail=f"{type(e).__name__}: {e}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--limit", type=int, help="process only the first N pending tracks")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["audio"]
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r["exclude_reason"]]
    os.makedirs(cfg["mel_dir"], exist_ok=True)

    report = {}
    if os.path.exists(cfg["report"]):
        with open(cfg["report"], encoding="utf-8", newline="") as f:
            report = {r["track_id"]: r for r in csv.DictReader(f)}
    wanted = {r["track_id"] for r in rows}
    report = {k: v for k, v in report.items() if k in wanted}
    done = {k for k, v in report.items() if v["status"] == "too_short"
            or os.path.exists(os.path.join(cfg["mel_dir"], f"{k}.npy"))}
    pending = [r for r in rows if r["track_id"] not in done][:args.limit]
    print(f"tracks={len(rows)} done={len(done)} pending={len(pending)}", flush=True)

    start = time.time()
    with cf.ProcessPoolExecutor(cfg["workers"]) as pool:
        futures = [pool.submit(process, r, cfg) for r in pending]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            res = fut.result()
            report[res["track_id"]] = res
            if i % 100 == 0 or i == len(pending):
                print(f"{i}/{len(pending)} elapsed={time.time() - start:.0f}s", flush=True)

    with open(cfg["report"], "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
        w.writeheader()
        w.writerows(report.values())

    statuses = {}
    for r in report.values():
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    print(f"statuses={statuses}")
    for r in report.values():
        if r["status"] == "failed":
            print("FAILED", r["track_id"], r["detail"])


if __name__ == "__main__":
    main()
