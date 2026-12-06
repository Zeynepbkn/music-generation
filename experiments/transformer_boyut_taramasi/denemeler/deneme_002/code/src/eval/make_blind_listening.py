"""Blind listening set for the Transformer diagnostics: real-token, tagged and untagged clips under anonymous names,
loudness-matched, in shuffled order, with a local page for rating them.

Everything goes to experiments/<run>/listening/<set>/: the page and its clips in sayfa/ (the only folder to serve),
the answer key and set description beside it, where the ratings are analysed later."""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys

import numpy as np
import pyloudnorm
import soundfile as sf
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.experiments import ROOT  # noqa: E402

# condition -> (folder relative to experiments/<run>/diagnostics, filename suffix)
CONDITIONS = {"gercek": ("gercek_tokenler", "gercek_tokenler"),
              "etiketli": ("sampling/{sampling}", "uretilen"),
              "etiketsiz": ("sampling/{sampling}", "etiketsiz")}
STYLES = ["ambient", "chillout", "classical", "easylistening", "electronic", "jazz", "lofi", "newage", "other", "soundtrack"]

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kör Dinleme Testi</title>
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
.row { margin:6px 0; } .q { color:var(--muted); font-size:14px; margin-right:8px; }
audio { width:100%; margin:6px 0; }
label { margin-right:12px; white-space:nowrap; }
select, input[type=text] { font:inherit; padding:3px 6px; background:transparent; color:inherit; border:1px solid var(--line); border-radius:4px; }
input[type=text] { width:100%; box-sizing:border-box; }
</style></head><body>
<header><h1>Kör Dinleme Testi</h1><div><span id="progress"></span> <button id="save">Sonuçları CSV indir</button></div></header>
<p class="intro">Her parça 30 saniye. Bazıları gerçek parçalardan, bazıları modelin bestelediği müziklerden; hepsi aynı renderer ile
sese çevrildi ve aynı ses seviyesine getirildi, yani ses kalitesi (buğu, sis) ipucu değildir. Müziğin kendisine odaklan.
Cevaplar bu tarayıcıda otomatik saklanır; bitince "Sonuçları CSV indir"e bas.</p>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__, STYLES = __STYLES__, KEY = "blind-listening-__NAME__";
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
const set = (id, field, value) => { saved[id] = {...(saved[id] || {}), [field]: value}; store(); update(); };
const list = document.getElementById("list"), progress = document.getElementById("progress");
const complete = s => s && s.source && s.style && s.musicality;
const update = () => { progress.textContent = ITEMS.filter(i => complete(saved[i.id])).length + " / " + ITEMS.length + " tamamlandı"; };
function radios(it, field, options) {
  const box = document.createElement("span");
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
ITEMS.forEach((it, n) => {
  const cur = saved[it.id] || {};
  const d = document.createElement("div"); d.className = "item";
  const h = document.createElement("h2"); h.textContent = "Parça " + (n + 1);
  const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = it.file;
  au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); }));
  const style = document.createElement("select");
  [["", "seç…"], ...STYLES.map(s => [s, s]), ["emin_degilim", "emin değilim"]].forEach(([v, t]) => {
    const o = document.createElement("option"); o.value = v; o.textContent = t; o.selected = cur.style === v; style.appendChild(o);
  });
  style.addEventListener("change", () => set(it.id, "style", style.value));
  const rep = document.createElement("label"), box = document.createElement("input");
  box.type = "checkbox"; box.checked = !!cur.repetitive;
  box.addEventListener("change", () => set(it.id, "repetitive", box.checked ? 1 : 0));
  rep.append(box, " kısa bir döngüyü tekrarlıyor");
  const note = document.createElement("input"); note.type = "text"; note.placeholder = "Not (isteğe bağlı)"; note.value = cur.note || "";
  note.addEventListener("input", () => set(it.id, "note", note.value));
  d.append(h, au,
    row("Kaynak:", radios(it, "source", [["gercek", "gerçek parça"], ["uretilen", "model üretimi"]])),
    row("Stil:", style),
    row("Müzikalite:", radios(it, "musicality", [["1", "1 müzik değil"], ["2", "2"], ["3", "3"], ["4", "4"], ["5", "5 tamamen müzik"]])),
    row("", rep), note);
  list.appendChild(d);
});
update();
document.getElementById("save").addEventListener("click", () => {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  const rows = [["id", "source", "style", "musicality", "repetitive", "note"].join(",")].concat(ITEMS.map(i => {
    const s = saved[i.id] || {}; return [i.id, s.source, s.style, s.musicality, s.repetitive || 0, s.note].map(esc).join(",");
  }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + rows.join("\\n")], {type: "text/csv;charset=utf-8"}));
  a.download = "kor_dinleme___NAME__.csv"; a.click();
});
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="transformer_main")
    p.add_argument("--sampling", default="cfg3_temp1_topk250", help="folder name under experiments/<run>/diagnostics/sampling")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    name = f"{args.run}_{args.sampling}_seed{args.seed}"
    key_dir = os.path.join(ROOT, args.run, "listening", name)
    page_dir = os.path.join(key_dir, "sayfa")
    clip_dir = os.path.join(page_dir, "audio")
    os.makedirs(clip_dir, exist_ok=True)
    os.makedirs(key_dir, exist_ok=True)

    clips = []
    for condition, (folder, suffix) in CONDITIONS.items():
        pattern = os.path.join(ROOT, args.run, "diagnostics", folder.format(sampling=args.sampling), f"*_{suffix}.wav")
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise SystemExit(f"no clips for {condition}: {pattern}")
        for path in paths:
            style, track_id = re.match(rf"([a-z]+)_(.+)_{suffix}\.wav$", os.path.basename(path)).groups()
            clips.append({"condition": condition, "style": style, "track_id": track_id, "source_file": path.replace("\\", "/")})

    rng = random.Random(args.seed)
    rng.shuffle(clips)
    meter = pyloudnorm.Meter(audio["sample_rate"])
    waves = [sf.read(c["source_file"], dtype="float32") for c in clips]
    loudness = [meter.integrated_loudness(wav) for wav, _ in waves]
    # one level for every clip, low enough that none has to be peak-limited: level differences would be a cue
    ceiling = min(lufs + 20 * np.log10(audio["max_peak"] / np.abs(wav).max()) for (wav, _), lufs in zip(waves, loudness))
    target = min(audio["target_lufs"], float(ceiling))
    items = []
    for n, (clip, (wav, rate), lufs) in enumerate(zip(clips, waves, loudness), 1):
        clip["id"] = f"parca_{n:02d}"
        sf.write(os.path.join(clip_dir, f"{clip['id']}.wav"), wav * 10 ** ((target - lufs) / 20), rate, subtype="PCM_16")
        items.append({"id": clip["id"], "file": f"audio/{clip['id']}.wav"})

    page = (PAGE.replace("__ITEMS__", json.dumps(items)).replace("__STYLES__", json.dumps(STYLES))
            .replace("__NAME__", name))
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    with open(os.path.join(key_dir, "key.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "condition", "style", "track_id", "source_file"])
        writer.writeheader()
        writer.writerows({k: c[k] for k in writer.fieldnames} for c in clips)
    with open(os.path.join(key_dir, "set.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "name": name, "clips": len(clips), "lufs": round(target, 2),
                   "max_peak": audio["max_peak"], "styles": STYLES}, f, indent=2)
    print(f"{name}: {len(clips)} clips -> {page_dir}/index.html; key -> {key_dir}/key.csv")


if __name__ == "__main__":
    main()
