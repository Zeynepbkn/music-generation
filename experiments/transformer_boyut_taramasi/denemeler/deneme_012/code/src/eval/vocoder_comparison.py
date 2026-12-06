"""Compare the trained Vocos vocoder with Griffin-Lim on validation audio: measurements and a blind listening page.

Both systems get the same input, the log-mel of the 22.05 kHz validation audio (the vocoder cache,
src/data/export_vocoder_audio.py: 3 fixed 10 s chunks per validation track), and are compared with that audio.

measure  every validation chunk: mel L1 in dB (the models' own feature) and multi-resolution log-STFT distance,
         plus brightness (audio_measures.brightness: spectral centroid, 85 % roll-off, zero-crossing rate) of the
         reference, Vocos and Griffin-Lim audio. Per clip in vocoder_metrics.csv; means, how far each system is from the
         reference, and paired Wilcoxon tests in vocoder_metrics.json
listen   --per-style tracks per style, middle chunk: reference (22 kHz) plus A and B, where A/B is Griffin-Lim or
         Vocos in random order (key in cevap_anahtari.json). All three loudness matched. Serve sayfa/ with
         src/eval/listening_server.py; answers: id,choice,artifact_a,artifact_b,note.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import collections
import concurrent.futures as cf
import csv
import json
import random
import sys
import warnings

import librosa
import numpy as np
import pyloudnorm
import soundfile as sf
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.eval.audio_measures import BRIGHTNESS, brightness  # noqa: E402
from src.models.vocos import MelFeatures, Vocos  # noqa: E402
from src.train.train_vocos import stft_distance  # noqa: E402

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vocoder Karşılaştırma</title>
<style>
:root { --bg:#fafaf7; --fg:#1f2328; --muted:#5f6b76; --line:#dcdcd4; --accent:#2f6f5e; --card:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#16191c; --fg:#e7e9ea; --muted:#9aa5af; --line:#30363c; --accent:#6fc2a9; --card:#1e2226; } }
body { margin:0 auto; max-width:860px; padding:16px; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:28px 0 8px; }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:8px 0; }
.meta { color:var(--muted); font-size:13px; }
.trio { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; } @media (max-width:600px) { .trio { grid-template-columns:1fr; } }
audio { width:100%; } .q { margin-top:6px; } label { margin-right:12px; white-space:nowrap; display:inline-block; }
input[type=text] { width:100%; box-sizing:border-box; font:inherit; padding:4px 6px; margin-top:6px; background:transparent; color:inherit; border:1px solid var(--line); border-radius:4px; }
</style></head><body>
<header><h1>Vocoder Karşılaştırma</h1><div><span id="progress"></span> <span id="autosave" class="meta"></span></div></header>
<p class="meta">Her parçadan 10 saniye. <b>Referans</b>: modelin gördüğü 22 kHz ses. <b>A</b> ve <b>B</b>: aynı sesin mel
spektrogramından iki farklı yöntemle geri kurulmuş hali; hangisinin hangisi olduğu her parçada rastgele. Üçü aynı ses
seviyesinde. Kulaklıkla dinlemen önerilir. Cevaplar otomatik olarak proje klasörüne kaydedilir.</p>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "vocoder-comparison";
let saved = {}; try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
function csvText() {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  return [["id","choice","artifact_a","artifact_b","note"].join(",")].concat(ITEMS.map(i => {
    const s = saved[i.id] || {}; return [i.id, s.choice, s.artifact_a ? 1 : "", s.artifact_b ? 1 : "", s.note].map(esc).join(",");
  })).join("\\n");
}
let timer = null;
function push() { clearTimeout(timer); timer = setTimeout(() => { const st = document.getElementById("autosave");
  fetch("kaydet", {method:"POST", headers:{"Content-Type":"text/csv; charset=utf-8"}, body: csvText()})
    .then(r => { st.textContent = r.ok ? "✓ proje klasörüne kaydedildi" : "otomatik kayıt yapılamadı"; })
    .catch(() => { st.textContent = "otomatik kayıt yok"; }); }, 400); }
const update = () => { const done = ITEMS.filter(i => saved[i.id] && saved[i.id].choice).length;
  document.getElementById("progress").textContent = done + " / " + ITEMS.length + " tamamlandı"; push(); };
const set = (id, field, v) => { saved[id] = {...(saved[id]||{}), [field]: v}; store(); update(); };
const list = document.getElementById("list"); let group = null;
for (const it of ITEMS) {
  if (it.group !== group) { group = it.group; const h = document.createElement("h2"); h.textContent = group; list.appendChild(h); }
  const d = document.createElement("div"); d.className = "item"; const cur = saved[it.id] || {};
  const meta = document.createElement("div"); meta.className = "meta"; meta.textContent = it.id; d.appendChild(meta);
  const trio = document.createElement("div"); trio.className = "trio";
  [["Referans (22 kHz)", it.ref], ["A", it.a], ["B", it.b]].forEach(([t, src]) => {
    const c = document.createElement("div"); const l = document.createElement("div"); l.className = "meta"; l.textContent = t;
    const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = src;
    au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); }));
    c.append(l, au); trio.appendChild(c); });
  d.appendChild(trio);
  const q = document.createElement("div"); q.className = "q"; q.append("Hangisi referansa daha yakın (daha az boğuk / bulanık)? ");
  for (const [v, t] of [["A","A"],["B","B"],["esit","Fark yok"]]) { const l = document.createElement("label"); const r = document.createElement("input");
    r.type = "radio"; r.name = it.id + "choice"; r.checked = cur.choice === v; r.addEventListener("change", () => set(it.id, "choice", v));
    l.append(r, " " + t); q.appendChild(l); }
  d.appendChild(q);
  const q2 = document.createElement("div"); q2.className = "q"; q2.append("Yeni bir bozukluk var mı (cızırtı, metalik ses, tıkırtı)? ");
  for (const f of ["a","b"]) { const l = document.createElement("label"); const c = document.createElement("input");
    c.type = "checkbox"; c.checked = !!cur["artifact_" + f]; c.addEventListener("change", () => set(it.id, "artifact_" + f, c.checked));
    l.append(c, " " + f.toUpperCase() + "'da var"); q2.appendChild(l); }
  d.appendChild(q2);
  const note = document.createElement("input"); note.type = "text"; note.placeholder = "Not (isteğe bağlı)"; note.value = cur.note || "";
  note.addEventListener("input", () => { saved[it.id] = {...(saved[it.id]||{}), note: note.value}; store(); push(); });
  d.appendChild(note); list.appendChild(d);
}
update();
</script></body></html>
"""


def griffin_lim(args):
    mel_db, audio, iters = args
    wav = librosa.feature.inverse.mel_to_audio(
        librosa.db_to_power(mel_db), sr=audio["sample_rate"], n_fft=audio["n_fft"], hop_length=audio["hop_length"],
        win_length=audio["win_length"], fmin=audio["fmin"], fmax=audio["fmax"], power=2.0, n_iter=iters)
    return np.clip(wav, -1, 1).astype(np.float32)


def brightness_job(args):
    return [brightness(w, args[1]) for w in args[0]]


def loudness_match(wav, rate, target=-20.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lufs = pyloudnorm.Meter(rate).integrated_loudness(wav.astype(np.float64))
    out = wav * 10 ** ((target - lufs) / 20) if np.isfinite(lufs) else wav
    peak = np.abs(out).max()
    return out * (0.97 / peak) if peak > 0.97 else out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="experiments/vocos_main/checkpoints/best.pt")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--audio-dir", default="data/cache/vocoder_audio")
    p.add_argument("--gl-iter", type=int, default=64)
    p.add_argument("--per-style", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--out-dir", help="default: <experiment>/diagnostics")
    args = p.parse_args()

    state = torch.load(args.checkpoint, map_location="cuda", weights_only=False)
    audio, sr = state["audio"], state["audio"]["sample_rate"]
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.checkpoint))), "diagnostics")
    os.makedirs(out_dir, exist_ok=True)
    gen = Vocos(state["config"]["model"], audio).cuda().eval()
    gen.load_state_dict(state["gen"])
    features = MelFeatures(audio).cuda()
    band_mean, band_std = state["band_mean"].cuda(), state["band_std"].cuda()

    rows = load_split(args.manifest, "validation")
    clips = [(r, c, w) for r in rows
             for c, w in enumerate(np.load(os.path.join(args.audio_dir, f"{r['track_id']}.npy")).astype(np.float32) / 32767)]
    print(f"clips={len(clips)} step={state['step']}", flush=True)

    with torch.no_grad():
        wavs = torch.from_numpy(np.stack([w for _, _, w in clips]))
        mels, vocos = [], []
        for i in range(0, len(wavs), 16):
            real = wavs[i:i + 16].cuda()
            mel = features(real)
            mels.append(mel.cpu().numpy())
            vocos.append(gen((mel - band_mean) / band_std).float().cpu().numpy())
        mels, vocos = np.concatenate(mels), np.concatenate(vocos)
    with cf.ProcessPoolExecutor(args.workers) as pool:
        gl = list(pool.map(griffin_lim, [(m, audio, args.gl_iter) for m in mels], chunksize=8))
    print("griffin-lim done", flush=True)

    with cf.ProcessPoolExecutor(args.workers) as pool:
        bright = list(pool.map(brightness_job, [((w, v[:len(w)], g[:len(w)]), sr) for (_, _, w), v, g in zip(clips, vocos, gl)],
                               chunksize=8))
    print("brightness done", flush=True)

    per_clip = []
    with torch.no_grad():
        for (r, c, w), mel, v, g, b in zip(clips, mels, vocos, gl, bright):
            real = torch.from_numpy(w).cuda()[None]
            row = {"track_id": r["track_id"], "style": r["style"], "chunk": c}
            for name, values in zip(("reference", "vocos", "griffinlim"), b):
                row.update({f"{name}_{k}": values[k] for k in BRIGHTNESS})
            for name, out in (("vocos", v), ("griffinlim", g)):
                n = min(len(w), len(out))
                fake = torch.from_numpy(np.ascontiguousarray(out[:n])).cuda()[None]
                row[f"{name}_mel_l1_db"] = float((features(fake) - features(real[:, :n])).abs().mean())
                row[f"{name}_stft"] = stft_distance(real[:, :n], fake)
            per_clip.append(row)
    with open(os.path.join(out_dir, "vocoder_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(per_clip[0]))
        writer.writeheader()
        writer.writerows(per_clip)
    summary = {"checkpoint": args.checkpoint, "step": state["step"], "clips": len(per_clip), "gl_iter": args.gl_iter}
    for metric in ("mel_l1_db", "stft"):
        v = np.array([x[f"vocos_{metric}"] for x in per_clip])
        g = np.array([x[f"griffinlim_{metric}"] for x in per_clip])
        summary[metric] = {"vocos": float(v.mean()), "griffinlim": float(g.mean()),
                           "vocos_better_share": float((v < g).mean()), "wilcoxon_p": float(wilcoxon(v, g).pvalue)}
    summary["brightness"] = {}
    for k in BRIGHTNESS:
        ref = np.array([x[f"reference_{k}"] for x in per_clip])
        v = np.array([x[f"vocos_{k}"] for x in per_clip])
        g = np.array([x[f"griffinlim_{k}"] for x in per_clip])
        summary["brightness"][k] = {
            "reference": float(ref.mean()), "vocos": float(v.mean()), "griffinlim": float(g.mean()),
            "vocos_vs_reference_pct": float(100 * np.mean(v / ref - 1)),
            "griffinlim_vs_reference_pct": float(100 * np.mean(g / ref - 1)),
            "vocos_closer_share": float((np.abs(v - ref) < np.abs(g - ref)).mean()),
            "closeness_wilcoxon_p": float(wilcoxon(np.abs(v - ref), np.abs(g - ref)).pvalue)}
    by_style = collections.defaultdict(list)
    for x in per_clip:
        by_style[x["style"]].append(x)
    summary["by_style_mel_l1_db"] = {s: {"vocos": float(np.mean([x["vocos_mel_l1_db"] for x in xs])),
                                         "griffinlim": float(np.mean([x["griffinlim_mel_l1_db"] for x in xs]))}
                                     for s, xs in sorted(by_style.items())}
    with open(os.path.join(out_dir, "vocoder_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in ("mel_l1_db", "stft", "brightness")}, indent=2), flush=True)

    # blind listening set: middle chunk (index 1) of --per-style tracks per style
    rng = random.Random(args.seed)
    page_dir = os.path.join(out_dir, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    index = {(r["track_id"], c): i for i, (r, c, _) in enumerate(clips)}
    styles = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r["track_id"]):
        styles[r["style"]].append(r)
    items, key = [], {}
    for style in sorted(styles):
        for n, r in enumerate(rng.sample(styles[style], min(args.per_style, len(styles[style]))), 1):
            i = index[(r["track_id"], 1)]
            name = f"{style}_{n:02d}"
            vocos_is_a = rng.random() < 0.5
            a, b = (vocos[i], gl[i]) if vocos_is_a else (gl[i], vocos[i])
            for suffix, sig in (("ref", clips[i][2]), ("a", a), ("b", b)):
                sf.write(os.path.join(page_dir, "audio", f"{name}_{suffix}.wav"), loudness_match(sig, sr), sr, subtype="PCM_16")
            key[name] = {"track_id": r["track_id"], "A": "vocos" if vocos_is_a else "griffinlim",
                         "B": "griffinlim" if vocos_is_a else "vocos"}
            items.append({"id": name, "group": style, "ref": f"audio/{name}_ref.wav", "a": f"audio/{name}_a.wav",
                          "b": f"audio/{name}_b.wav"})
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
    with open(os.path.join(out_dir, "dinleme", "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    print(f"listening items={len(items)} -> {page_dir}")


if __name__ == "__main__":
    main()
