"""Harmonic (melody, chords) versus percussive (drums, hits) balance along the whole chain, with a blind page for
checking the numbers by ear.

For every validation track that has Transformer diagnostics clips, five versions of the same 30 seconds are measured:
orijinal (the cleaned audio), mel_griffinlim (its mel turned back into sound), gercek_tokenler (its VQ-VAE tokens through
the renderer), etiketli and etiketsiz (tokens the Transformer generated with and without tags). Comparing neighbours
shows which step loses the melody. Everything is written to the experiment folder that holds the config."""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys

import librosa
import numpy as np
import pyloudnorm
import soundfile as sf
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.data.preprocess import load_clean  # noqa: E402
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.experiments import ROOT, snapshot_code  # noqa: E402
from src.generate.render import mel_to_audio  # noqa: E402

CONDITIONS = ("orijinal", "mel_griffinlim", "gercek_tokenler", "etiketli", "etiketsiz")
METRICS = ("harmonic_ratio", "chroma_clarity", "pitch_change", "flatness", "quiet_fraction")

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Melodi ve Vuruş Dinlemesi</title>
<style>
:root { --bg:#fafaf7; --fg:#1f2328; --muted:#5f6b76; --line:#dcdcd4; --accent:#2f6f5e; --card:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#16191c; --fg:#e7e9ea; --muted:#9aa5af; --line:#30363c; --accent:#6fc2a9; --card:#1e2226; } }
body { margin:0 auto; max-width:860px; padding:16px; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:22px; margin:0 0 4px; }
.intro { color:var(--muted); font-size:14px; margin:12px 0; }
button { font:inherit; padding:6px 12px; border:1px solid var(--accent); background:transparent; color:var(--accent); border-radius:6px; cursor:pointer; }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:10px 0; }
.item h2 { font-size:16px; margin:0; }
.row { margin:6px 0; } .q { display:block; color:var(--muted); font-size:14px; }
audio { width:100%; margin:6px 0; }
label { margin-right:12px; white-space:nowrap; }
details { margin:8px 0; } summary { cursor:pointer; color:var(--accent); font-size:14px; }
.part { color:var(--muted); font-size:14px; margin-top:6px; }
input[type=text] { font:inherit; padding:3px 6px; background:transparent; color:inherit; border:1px solid var(--line); border-radius:4px; width:100%; box-sizing:border-box; }
</style></head><body>
<header><h1>Melodi ve Vuruş Dinlemesi</h1><div><span id="progress"></span> <button id="save">Sonuçları CSV indir</button></div></header>
<p class="intro">Her parça 30 saniye; hepsi aynı ses seviyesine getirildi. Bazıları gerçek müzik, bazıları modelin ürettiği,
bazıları da aradaki ses dönüşüm adımlarından geçmiş halleri; hangisinin hangisi olduğu gizli. Her parça için önce üç soruyu
karışık sese göre cevapla. Sonra istersen "Ayrıştırmayı dinle" kısmını aç: bilgisayarın sesi melodi/akor (harmonik) ve
davul/vuruş (vurmalı) diye nasıl ayırdığını duyar, ayrımın doğru olup olmadığını işaretlersin. Cevaplar bu tarayıcıda
otomatik saklanır, ara verebilirsin; bitince "Sonuçları CSV indir"e bas.</p>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__, KEY = "harmonic-listening-__NAME__";
const SCALES = {
  melody: ["Melodi / akor ne kadar duyuluyor?", "hiç", "çok net"],
  drums: ["Davul / vuruş sesleri ne kadar baskın?", "hiç yok", "her şeyi bastırıyor"],
  noise: ["Uğultu / hışırtı / gürültü ne kadar var?", "hiç yok", "çok fazla"]};
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
const set = (id, field, value) => { saved[id] = {...(saved[id] || {}), [field]: value}; store(); update(); };
const list = document.getElementById("list"), progress = document.getElementById("progress");
const complete = s => s && s.melody && s.drums && s.noise;
const update = () => { progress.textContent = ITEMS.filter(i => complete(saved[i.id])).length + " / " + ITEMS.length + " tamamlandı"; };
function player(src) {
  const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = src;
  au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); }));
  return au;
}
function radios(it, field, options) {
  const box = document.createElement("div");
  options.forEach(([v, t]) => {
    const l = document.createElement("label"), r = document.createElement("input");
    r.type = "radio"; r.name = it.id + field; r.checked = (saved[it.id] || {})[field] === v;
    r.addEventListener("change", () => set(it.id, field, v));
    l.append(r, " " + t); box.appendChild(l);
  });
  return box;
}
function row(question, control) {
  const d = document.createElement("div"); d.className = "row";
  const q = document.createElement("span"); q.className = "q"; q.textContent = question;
  d.append(q, control); return d;
}
const scale = (low, high) => ["1", "2", "3", "4", "5"].map(v => [v, v === "1" ? "1 " + low : v === "5" ? "5 " + high : v]);
ITEMS.forEach((it, n) => {
  const cur = saved[it.id] || {};
  const d = document.createElement("div"); d.className = "item";
  const h = document.createElement("h2"); h.textContent = "Parça " + (n + 1);
  d.append(h, player(it.file));
  Object.entries(SCALES).forEach(([field, [q, low, high]]) => d.append(row(q, radios(it, field, scale(low, high)))));
  const more = document.createElement("details"), sum = document.createElement("summary");
  sum.textContent = "Ayrıştırmayı dinle (önce üstteki soruları cevapla)";
  const ph = document.createElement("div"); ph.className = "part"; ph.textContent = "Yalnız harmonik kısım (melodi, akor):";
  const pp = document.createElement("div"); pp.className = "part"; pp.textContent = "Yalnız vurmalı kısım (davul, vuruş):";
  more.append(sum, ph, player(it.harmonic), pp, player(it.percussive),
    row("Ayrıştırma doğru mu? (melodi harmonikte, davul vurmalıda mı?)",
        radios(it, "split_ok", [["evet", "evet"], ["kismen", "kısmen"], ["hayir", "hayır"]])));
  const note = document.createElement("input"); note.type = "text"; note.placeholder = "Not (isteğe bağlı)"; note.value = cur.note || "";
  note.addEventListener("input", () => set(it.id, "note", note.value));
  d.append(more, note);
  list.appendChild(d);
});
update();
document.getElementById("save").addEventListener("click", () => {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  const fields = ["id", "melody", "drums", "noise", "split_ok", "note"];
  const rows = [fields.join(",")].concat(ITEMS.map(i => fields.map(f => f === "id" ? i.id : (saved[i.id] || {})[f]).map(esc).join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + rows.join("\\n")], {type: "text/csv;charset=utf-8"}));
  a.download = "melodi_vurus___NAME__.csv"; a.click();
});
</script></body></html>
"""


def split(wav, cfg):
    h = cfg["hpss"]
    return librosa.effects.hpss(wav, margin=h["margin"], n_fft=h["n_fft"], hop_length=h["hop_length"])


def measure(wav, rate, cfg):
    """Share of energy in the harmonic part, how clearly the harmonic part names pitch classes, how noise-like the sound
    is, and how much of the clip is quiet. Clarity and flatness skip the quiet frames.
    pitch_change: the chroma of the harmonic part averaged over blocks of a few frames, and the mean change of that
    pitch-class distribution from one block to the next (0 = the same notes throughout, 1 = entirely new notes).
    A drone or hum keeps it low even when its chroma is clear; blocks that are mostly quiet are skipped."""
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


def original_clips(track_id, row, src_cfg, audio, frames):
    """The cleaned audio and the cached mel of the same frames the diagnostics took from the token file."""
    tokens = np.load(os.path.join(src_cfg["data"]["token_dir"], f"{track_id}.npy"), mmap_mode="r")
    stride = round(audio["sample_rate"] / audio["hop_length"] / FRAME_RATE)
    start = max(0, (tokens.shape[1] - frames) // 2) * stride
    length = frames * stride
    clean, _ = load_clean(row["path"], audio)
    mel = np.load(os.path.join(audio["mel_dir"], f"{track_id}.npy")).astype(np.float32)[:, start:start + length]
    hop = audio["hop_length"]
    return clean[start * hop:(start + length) * hop], mel


def chain_tests(clips):
    """Paired Wilcoxon tests between neighbouring steps of the chain, over the same tracks."""
    by = {(c["condition"], c["track_id"]): c for c in clips}
    tracks = sorted({c["track_id"] for c in clips})
    tests = {}
    for a, b in zip(CONDITIONS, CONDITIONS[1:]):
        for m in METRICS:
            x = np.array([by[(a, t)][m] for t in tracks])
            y = np.array([by[(b, t)][m] for t in tracks])
            p = float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
            tests[f"{a}->{b}"] = {**tests.get(f"{a}->{b}", {}), m: {"mean_change": float((y - x).mean()), "p": p}}
    return tests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="experiments/<name>/config.yaml")
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = os.path.dirname(args.config)
    snapshot_code(out)
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    with open(os.path.join(ROOT, cfg["source_experiment"], "config_resolved.yaml"), encoding="utf-8") as f:
        src_cfg = yaml.safe_load(f)
    rows = {r["track_id"]: r for r in load_split(src_cfg["data"]["manifest"], "validation")}
    diag = os.path.join(ROOT, cfg["source_experiment"], "diagnostics")
    frames = round(cfg["gen_seconds"] * FRAME_RATE)

    clip_dir, page_dir = os.path.join(out, "kesitler"), os.path.join(out, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    os.makedirs(os.path.join(out, "olcumler"), exist_ok=True)
    clips = []
    for real in sorted(glob.glob(os.path.join(diag, "gercek_tokenler", "*_gercek_tokenler.wav"))):
        style, track_id = re.match(r"([a-z]+)_(.+)_gercek_tokenler\.wav$", os.path.basename(real)).groups()
        stem = f"{style}_{track_id}"
        made = {c: os.path.join(clip_dir, c, f"{stem}.wav") for c in ("orijinal", "mel_griffinlim")}
        if not all(os.path.exists(path) for path in made.values()):
            wav, mel = original_clips(track_id, rows[track_id], src_cfg, audio, frames)
            for c, w in (("orijinal", wav), ("mel_griffinlim", mel_to_audio(mel, audio, cfg["griffin_lim_iters"]))):
                os.makedirs(os.path.dirname(made[c]), exist_ok=True)
                sf.write(made[c], np.clip(w, -1, 1), audio["sample_rate"], subtype="PCM_16")
        sampling = os.path.join(diag, "sampling", cfg["sampling"])
        sources = {**made, "gercek_tokenler": real, "etiketli": os.path.join(sampling, f"{stem}_uretilen.wav"),
                   "etiketsiz": os.path.join(sampling, f"{stem}_etiketsiz.wav")}
        for c in CONDITIONS:
            clips.append({"condition": c, "style": style, "track_id": track_id,
                          "source_file": sources[c].replace("\\", "/")})
        print(f"{stem}: 5 versions", flush=True)

    random.Random(cfg["seed"]).shuffle(clips)
    meter = pyloudnorm.Meter(audio["sample_rate"])
    waves = [sf.read(c["source_file"], dtype="float32")[0] for c in clips]
    loudness = [meter.integrated_loudness(w) for w in waves]
    # one level for every clip, low enough that none needs limiting; the parts keep the gain of their mix
    ceiling = min(lufs + 20 * np.log10(audio["max_peak"] / np.abs(w).max()) for w, lufs in zip(waves, loudness))
    target = min(audio["target_lufs"], float(ceiling))
    items = []
    for n, (clip, wav, lufs) in enumerate(zip(clips, waves, loudness), 1):
        clip["id"] = f"parca_{n:02d}"
        metrics, harmonic, percussive = measure(wav, audio["sample_rate"], cfg)
        clip.update(metrics)
        gain = 10 ** ((target - lufs) / 20)
        files = {}
        for part, w in (("file", wav), ("harmonic", harmonic), ("percussive", percussive)):
            name = f"{clip['id']}.wav" if part == "file" else f"{clip['id']}_{part}.wav"
            sf.write(os.path.join(page_dir, "audio", name), np.clip(w * gain, -1, 1), audio["sample_rate"], subtype="PCM_16")
            files[part] = f"audio/{name}"
        items.append({"id": clip["id"], **files})
        print(f"{clip['id']} {clip['condition']:<16} harmonic={metrics['harmonic_ratio']:.3f} "
              f"clarity={metrics['chroma_clarity']:.3f} change={metrics['pitch_change']:.3f} flatness={metrics['flatness']:.4f}", flush=True)

    clips.sort(key=lambda c: (CONDITIONS.index(c["condition"]), c["style"]))
    columns = ["id", "condition", "style", "track_id", *METRICS, "source_file"]
    with open(os.path.join(out, "olcumler", "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: c[k] for k in columns} for c in clips)
    summary = {"config": cfg, "lufs": round(target, 2), "tracks": len(clips) // len(CONDITIONS),
               "per_condition": {c: {m: {"mean": float(np.mean([x[m] for x in clips if x["condition"] == c])),
                                         "std": float(np.std([x[m] for x in clips if x["condition"] == c], ddof=1))}
                                     for m in METRICS} for c in CONDITIONS},
               "chain_tests": chain_tests(clips)}
    with open(os.path.join(out, "olcumler", "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "dinleme", "key.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "condition", "style", "track_id", "source_file"])
        writer.writeheader()
        writer.writerows({k: c[k] for k in writer.fieldnames} for c in sorted(clips, key=lambda c: c["id"]))
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__ITEMS__", json.dumps(items)).replace("__NAME__", cfg["name"]))

    for c in CONDITIONS:
        s = summary["per_condition"][c]
        print(f"{c:<16} " + "  ".join(f"{m}={s[m]['mean']:.3f}±{s[m]['std']:.3f}" for m in METRICS))
    print(f"{len(clips)} clips -> {page_dir}/index.html")


if __name__ == "__main__":
    main()
