"""Cut mid-track excerpts per style and mix, and write a local page for rating them."""
import argparse
import collections
import csv
import json
import os
import random

import numpy as np
import soundfile as sf
import yaml

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dinleme Testi</title>
<style>
:root { --bg:#fafaf7; --fg:#1f2328; --muted:#5f6b76; --line:#dcdcd4; --accent:#2f6f5e; --card:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#16191c; --fg:#e7e9ea; --muted:#9aa5af; --line:#30363c; --accent:#6fc2a9; --card:#1e2226; } }
body { margin:0 auto; max-width:860px; padding:16px; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:28px 0 8px; }
button { font:inherit; padding:6px 12px; border:1px solid var(--accent); background:transparent; color:var(--accent); border-radius:6px; cursor:pointer; }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:8px 0; }
.meta { color:var(--muted); font-size:13px; overflow-wrap:anywhere; }
audio { width:100%; margin:6px 0; }
label { margin-right:14px; } input[type=text] { width:100%; box-sizing:border-box; font:inherit; padding:4px 6px; margin-top:6px; background:transparent; color:inherit; border:1px solid var(--line); border-radius:4px; }
</style></head><body>
<header><h1>Dinleme Testi</h1><div><span id="progress"></span> <button id="save">Sonuçları CSV indir</button></div></header>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "listening-ratings";
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
const list = document.getElementById("list");
const progress = document.getElementById("progress");
const update = () => {
  const done = ITEMS.filter(i => saved[i.id] && saved[i.id].rating).length;
  progress.textContent = done + " / " + ITEMS.length + " işaretlendi";
};
let group = null;
for (const it of ITEMS) {
  if (it.group !== group) {
    group = it.group;
    const h = document.createElement("h2"); h.textContent = group; list.appendChild(h);
  }
  const d = document.createElement("div"); d.className = "item";
  const cur = saved[it.id] || {};
  const meta = document.createElement("div"); meta.className = "meta"; meta.textContent = it.artist + " · " + it.tags;
  const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = it.file;
  au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); }));
  const opts = document.createElement("div");
  [["ok","Uygun"],["no","Uygun değil"],["vocal","Vokal var"]].forEach(([v,t]) => {
    const l = document.createElement("label"); const r = document.createElement("input");
    r.type = "radio"; r.name = it.id; r.checked = cur.rating === v;
    r.addEventListener("change", () => { saved[it.id] = {...(saved[it.id]||{}), rating:v}; store(); update(); });
    l.append(r, " " + t); opts.appendChild(l);
  });
  const note = document.createElement("input"); note.type = "text"; note.placeholder = "Not (isteğe bağlı)"; note.value = cur.note || "";
  note.addEventListener("input", () => { saved[it.id] = {...(saved[it.id]||{}), note:note.value}; store(); });
  d.append(meta, au, opts, note); list.appendChild(d);
}
update();
document.getElementById("save").addEventListener("click", () => {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  const rows = [["id","group","track_id","rating","note"].join(",")].concat(ITEMS.map(i => {
    const s = saved[i.id] || {}; return [i.id, i.group, i.track_id, s.rating, s.note].map(esc).join(",");
  }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + rows.join("\\n")], {type:"text/csv;charset=utf-8"}));
  a.download = "listening_ratings.csv"; a.click();
});
</script></body></html>
"""


def pick(rows, n, rng):
    """Spread picks across artists by cycling through them in shuffled order."""
    by_artist = collections.defaultdict(list)
    for r in rows:
        by_artist[r["artist"]].append(r)
    for tracks in by_artist.values():
        rng.shuffle(tracks)
    artists = list(by_artist)
    rng.shuffle(artists)
    picked = []
    while len(picked) < n and any(by_artist.values()):
        for a in artists:
            if by_artist[a] and len(picked) < n:
                picked.append(by_artist[a].pop())
    return picked


def excerpt(path, clip_s, peak):
    with sf.SoundFile(path) as f:
        frames = min(int(clip_s * f.samplerate), len(f))
        f.seek(max(0, (len(f) - frames) // 2))
        audio, rate = f.read(frames, dtype="float32", always_2d=True), f.samplerate
    mono = audio.mean(axis=1)
    top = float(np.abs(mono).max())
    if top == 0:
        raise ValueError("silent excerpt")
    return mono / top * peak, rate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--config", default="configs/data.yaml")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["listening"]
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r["exclude_reason"]]

    groups = collections.defaultdict(list)
    for r in rows:
        groups[f"karışım: {r['mix']}" if r["mix"] else r["style"]].append(r)

    audio_dir = os.path.join(cfg["out_dir"], "audio")
    os.makedirs(audio_dir, exist_ok=True)
    rng = random.Random(cfg["seed"])
    peak = 10 ** (cfg["peak_dbfs"] / 20)
    items, errors = [], []
    for group in sorted(groups, key=lambda g: (g.startswith("karışım"), g)):
        slug = group.replace("karışım: ", "mix_")
        made = 0
        for i, r in enumerate(pick(groups[group], cfg["tracks_per_group"], rng), 1):
            try:
                mono, rate = excerpt(r["path"], cfg["clip_s"], peak)
            except (RuntimeError, ValueError, OSError) as e:
                errors.append(f"{r['path']}: {e}")
                continue
            name = f"{slug}_{i:02d}.wav"
            sf.write(os.path.join(audio_dir, name), mono, rate, subtype="PCM_16")
            items.append({"id": name[:-4], "group": group, "track_id": r["track_id"], "artist": r["artist"],
                          "tags": r["tags"].replace("|", ", "), "file": f"audio/{name}"})
            made += 1
        print(f"{group}: {made} ({len(groups[group])} parçadan)", flush=True)

    page = PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
    with open(os.path.join(cfg["out_dir"], "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print(f"items={len(items)} errors={len(errors)}")
    for e in errors[:20]:
        print("ERROR", e)


if __name__ == "__main__":
    main()
