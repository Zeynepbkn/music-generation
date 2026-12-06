"""Listening page: is the source audio muffled, or does our 22.05 kHz pipeline (or Griffin-Lim) make it muffled?

For train tracks of a source (default: the original MTG-Jamendo selection), the same 30 s from the
middle is written twice: the original file (native sample rate, mono) and the version the models
see (preprocess.load_clean: mono, 22.05 kHz, silence trimmed, loudness normalised), and a third time as the
log-mel of that version turned back into audio with Griffin-Lim (griffin_lim.n_iter), the path every output takes. All are peak
normalised to the same level. Each clip also gets its measured bandwidth (highest frequency within
50 dB of the 1-4 kHz level). Serve with src/eval/listening_server.py; answers are saved as CSV.
"""
import argparse
import collections
import csv
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from preprocess import load_clean, log_mel  # noqa: E402

CLIP_S = 30
PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ses Kalitesi Kontrolü</title>
<style>
:root { --bg:#fafaf7; --fg:#1f2328; --muted:#5f6b76; --line:#dcdcd4; --accent:#2f6f5e; --card:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#16191c; --fg:#e7e9ea; --muted:#9aa5af; --line:#30363c; --accent:#6fc2a9; --card:#1e2226; } }
body { margin:0 auto; max-width:860px; padding:16px; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:28px 0 8px; }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:8px 0; }
.meta { color:var(--muted); font-size:13px; overflow-wrap:anywhere; }
.pair { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; } @media (max-width:600px) { .pair { grid-template-columns:1fr; } }
audio { width:100%; } .q { margin-top:6px; } label { margin-right:12px; white-space:nowrap; display:inline-block; }
input[type=text] { width:100%; box-sizing:border-box; font:inherit; padding:4px 6px; margin-top:6px; background:transparent; color:inherit; border:1px solid var(--line); border-radius:4px; }
</style></head><body>
<header><h1>Ses Kalitesi Kontrolü</h1><div><span id="progress"></span> <span id="autosave" class="meta"></span></div></header>
<p class="meta">Her parçadan aynı 30 saniye iki kez var. <b>Orijinal</b>: indirilen dosyanın kendisi. <b>Modelin gördüğü</b>: veri
hattından geçmiş hali (mono, 22 kHz, sessizlik kırpılmış, ses seviyesi eşitlenmiş). İkisi aynı tepe seviyesine getirildi.
Üçüncüsü <b>Mel + Griffin-Lim</b>: modelin gördüğü halin mel spektrogramından geri kurulmuş ses; bugün bütün
çıktılar bu yoldan geçiyor. Kulaklıkla dinlemen önerilir. Cevaplar otomatik olarak proje klasörüne kaydedilir.</p>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "quality-check";
let saved = {}; try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
const Q = [["original", "Orijinalin kalitesi", [["iyi","İyi"],["bogük","Boğuk / kötü"]]],
           ["processed", "Modelin gördüğü hali, orijinale göre", [["ayni","Aynı ya da çok az fark"],["bogük","Belirgin boğuk"]]],
           ["griffinlim", "Mel + Griffin-Lim hali, modelin gördüğü hale göre", [["ayni","Aynı ya da çok az fark"],["bogük","Daha boğuk / bulanık"]]]];
function csvText() {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  return [["id","original","processed","griffinlim","track_id","note"].join(",")].concat(ITEMS.map(i => {
    const s = saved[i.id] || {}; return [i.id, s.original, s.processed, s.griffinlim, i.track_id, s.note].map(esc).join(",");
  })).join("\\n");
}
let timer = null;
function push() { clearTimeout(timer); timer = setTimeout(() => { const st = document.getElementById("autosave");
  fetch("kaydet", {method:"POST", headers:{"Content-Type":"text/csv; charset=utf-8"}, body: csvText()})
    .then(r => { st.textContent = r.ok ? "✓ proje klasörüne kaydedildi" : "otomatik kayıt yapılamadı"; })
    .catch(() => { st.textContent = "otomatik kayıt yok"; }); }, 400); }
const update = () => { const done = ITEMS.filter(i => saved[i.id] && saved[i.id].original && saved[i.id].processed && saved[i.id].griffinlim).length;
  document.getElementById("progress").textContent = done + " / " + ITEMS.length + " tamamlandı"; push(); };
const list = document.getElementById("list"); let group = null;
for (const it of ITEMS) {
  if (it.group !== group) { group = it.group; const h = document.createElement("h2"); h.textContent = group; list.appendChild(h); }
  const d = document.createElement("div"); d.className = "item"; const cur = saved[it.id] || {};
  const meta = document.createElement("div"); meta.className = "meta"; meta.textContent = it.id + " · " + it.artist + " · " + it.info; d.appendChild(meta);
  const pair = document.createElement("div"); pair.className = "pair";
  [["Orijinal", it.original], ["Modelin gördüğü (22 kHz)", it.processed], ["Mel + Griffin-Lim", it.griffinlim]].forEach(([t, src]) => {
    const c = document.createElement("div"); const l = document.createElement("div"); l.className = "meta"; l.textContent = t;
    const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = src;
    au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); }));
    c.append(l, au); pair.appendChild(c); });
  d.appendChild(pair);
  for (const [field, text, opts] of Q) {
    const q = document.createElement("div"); q.className = "q"; q.append(text + ": ");
    for (const [v, t] of opts) { const l = document.createElement("label"); const r = document.createElement("input");
      r.type = "radio"; r.name = it.id + field; r.checked = cur[field] === v;
      r.addEventListener("change", () => { saved[it.id] = {...(saved[it.id]||{}), [field]: v}; store(); update(); });
      l.append(r, " " + t); q.appendChild(l); }
    d.appendChild(q);
  }
  const note = document.createElement("input"); note.type = "text"; note.placeholder = "Not (isteğe bağlı)"; note.value = cur.note || "";
  note.addEventListener("input", () => { saved[it.id] = {...(saved[it.id]||{}), note: note.value}; store(); push(); });
  d.appendChild(note); list.appendChild(d);
}
update();
</script></body></html>
"""


def bandwidth_khz(y, rate):
    n = 4096
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::n // 2] * np.hanning(n)
    spec = 10 * np.log10((np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(0) + 1e-12)
    f = np.fft.rfftfreq(n, 1 / rate)
    ref = spec[(f > 1000) & (f < 4000)].mean()
    return f[np.where(spec > ref - 50)[0].max()] / 1000


def middle(y, rate):
    n = min(len(y), CLIP_S * rate)
    start = (len(y) - n) // 2
    return y[start:start + n]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--source", default="mtg-jamendo (m-a-p/MTG)", help="manifest 'source' value to sample from")
    p.add_argument("--per-style", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="experiments/veri_kontrolleri/ses_kalitesi_dinleme/sayfa")
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        full = yaml.safe_load(f)
    audio_cfg, gl_iter = full["audio"], full["griffin_lim"]["n_iter"]
    with open(args.manifest, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train" and r["source"] == args.source]

    by_style = collections.defaultdict(list)
    for r in rows:
        by_style[r["style"]].append(r)
    rng = random.Random(args.seed)
    os.makedirs(os.path.join(args.out_dir, "audio"), exist_ok=True)
    items = []
    for style in sorted(by_style):
        for i, r in enumerate(rng.sample(by_style[style], min(args.per_style, len(by_style[style]))), 1):
            name = f"{style}_{i:02d}"
            y, rate = sf.read(r["path"], dtype="float32", always_2d=True)
            orig = middle(y.mean(axis=1), rate)
            clean, _ = load_clean(r["path"], audio_cfg)
            proc = middle(clean, audio_cfg["sample_rate"])
            gl = librosa.feature.inverse.mel_to_audio(
                librosa.db_to_power(log_mel(proc, audio_cfg)), sr=audio_cfg["sample_rate"], n_fft=audio_cfg["n_fft"],
                hop_length=audio_cfg["hop_length"], win_length=audio_cfg["win_length"], fmin=audio_cfg["fmin"],
                fmax=audio_cfg["fmax"], power=2.0, n_iter=gl_iter)
            for suffix, sig, sr in (("orijinal", orig, rate), ("22khz", proc, audio_cfg["sample_rate"]),
                                    ("griffinlim", gl, audio_cfg["sample_rate"])):
                sf.write(os.path.join(args.out_dir, "audio", f"{name}_{suffix}.wav"), sig / np.abs(sig).max() * 0.89,
                         sr, subtype="PCM_16")
            bw = bandwidth_khz(orig, rate)
            items.append({"id": name, "group": style, "track_id": r["track_id"], "artist": r["artist"],
                          "info": f"kaynak {rate / 1000:g} kHz, frekanslar ~{bw:.1f} kHz'e kadar; modelin gördüğü en fazla 11 kHz",
                          "original": f"audio/{name}_orijinal.wav", "processed": f"audio/{name}_22khz.wav",
                          "griffinlim": f"audio/{name}_griffinlim.wav"})
        print(style, "done", flush=True)
    with open(os.path.join(args.out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
    print(f"items={len(items)}")


if __name__ == "__main__":
    main()
