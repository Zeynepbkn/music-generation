"""Cut mid-track excerpts per style and mix, and write a local page for rating them.

Used for the Jamendo cleaning check (tracks.csv) and for new sources such as FMA (--manifest
data/manifests/fma_downloads.csv --out-dir experiments/veri_kontrolleri/fma_dinleme/sayfa).
Serve the page with src/eval/listening_server.py so every answer is saved into the project.
"""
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
<title>__TITLE__</title>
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
<header><h1>__TITLE__</h1><div><span id="progress"></span> <button id="save">Sonuçları CSV indir</button> <span id="autosave" class="meta"></span></div></header>
<p class="meta">__INTRO__</p>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "__KEY__";
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
const list = document.getElementById("list");
const progress = document.getElementById("progress");
function csvText() {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  return [["id","group","track_id","rating","note"].join(",")].concat(ITEMS.map(i => {
    const s = saved[i.id] || {}; return [i.id, i.group, i.track_id, s.rating, s.note].map(esc).join(",");
  })).join("\\n");
}
// every answer is also sent to src/eval/listening_server.py, which writes it into the project folder;
// with a plain static server the request fails and the download button remains the way out
let pushTimer = null;
function push() {
  clearTimeout(pushTimer);
  pushTimer = setTimeout(() => {
    const status = document.getElementById("autosave");
    fetch("kaydet", {method: "POST", headers: {"Content-Type": "text/csv; charset=utf-8"}, body: csvText()})
      .then(r => { status.textContent = r.ok ? "✓ proje klasörüne kaydedildi" : "otomatik kayıt yapılamadı, CSV indir'i kullan"; })
      .catch(() => { status.textContent = "otomatik kayıt yok, CSV indir'i kullan"; });
  }, 400);
}
const update = () => {
  const done = ITEMS.filter(i => saved[i.id] && saved[i.id].rating).length;
  progress.textContent = done + " / " + ITEMS.length + " işaretlendi";
  push();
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
  note.addEventListener("input", () => { saved[it.id] = {...(saved[it.id]||{}), note:note.value}; store(); push(); });
  d.append(meta, au, opts, note); list.appendChild(d);
}
update();
document.getElementById("save").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + csvText()], {type:"text/csv;charset=utf-8"}));
  a.download = "listening_ratings.csv"; a.click();
});
</script></body></html>
"""


def pick_ranked(rows, n, score, per_artist):
    """Highest-scoring tracks first, at most `per_artist` from one artist."""
    picked, seen = [], collections.Counter()
    for r in sorted(rows, key=lambda r: -float(score[r["track_id"]])):
        if seen[r["artist"]] < per_artist and len(picked) < n:
            seen[r["artist"]] += 1
            picked.append(r)
    return picked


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
    p.add_argument("--out-dir", help="default: listening.out_dir in the config")
    p.add_argument("--tracks-per-group", type=int, help="default: listening.tracks_per_group in the config")
    p.add_argument("--clip-s", type=float, help="excerpt length in seconds; default: listening.clip_s in the config")
    p.add_argument("--title", default="Dinleme Testi")
    p.add_argument("--intro", default="")
    p.add_argument("--key", default="listening-ratings", help="browser storage key; one per listening set")
    p.add_argument("--skip-ratings", nargs="*", default=[], help="ratings CSVs whose tracks were already heard")
    p.add_argument("--exclude-genres", default="", help="comma-separated genre names (FMA 'genres' column) to leave out")
    p.add_argument("--scores", help="CSV with track_id and --score-column; picks the highest scores instead of random")
    p.add_argument("--score-column", default="train_sim")
    p.add_argument("--per-artist", type=int, default=2, help="with --scores: most tracks from one artist per group")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["listening"]
    cfg["out_dir"] = args.out_dir or cfg["out_dir"]
    cfg["tracks_per_group"] = args.tracks_per_group or cfg["tracks_per_group"]
    cfg["clip_s"] = args.clip_s or cfg["clip_s"]
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r.get("exclude_reason")]
    heard = set()
    for path in args.skip_ratings:
        with open(path, encoding="utf-8-sig", newline="") as f:
            heard |= {r["track_id"] for r in csv.DictReader(f)}
    excluded = {g.strip() for g in args.exclude_genres.split(",") if g.strip()}
    rows = [r for r in rows if r["track_id"] not in heard and not excluded & set(r.get("genres", "").split("|"))]
    score = None
    if args.scores:
        with open(args.scores, encoding="utf-8", newline="") as f:
            score = {r["track_id"]: r[args.score_column] for r in csv.DictReader(f)}
        rows = [r for r in rows if r["track_id"] in score]

    groups = collections.defaultdict(list)
    for r in rows:
        groups[f"karışım: {r['mix']}" if r.get("mix") else r["style"]].append(r)

    audio_dir = os.path.join(cfg["out_dir"], "audio")
    os.makedirs(audio_dir, exist_ok=True)
    rng = random.Random(cfg["seed"])
    peak = 10 ** (cfg["peak_dbfs"] / 20)
    items, errors = [], []
    for group in sorted(groups, key=lambda g: (g.startswith("karışım"), g)):
        slug = group.replace("karışım: ", "mix_")
        made = 0
        chosen = (pick_ranked(groups[group], cfg["tracks_per_group"], score, args.per_artist) if score
                  else pick(groups[group], cfg["tracks_per_group"], rng))
        for i, r in enumerate(chosen, 1):
            try:
                mono, rate = excerpt(r["path"], cfg["clip_s"], peak)
            except (RuntimeError, ValueError, OSError) as e:
                errors.append(f"{r['path']}: {e}")
                continue
            name = f"{slug}_{i:02d}.wav"
            sf.write(os.path.join(audio_dir, name), mono, rate, subtype="PCM_16")
            described = r.get("genres") or r.get("tags", "")  # FMA: genre path; Jamendo: its tags
            items.append({"id": name[:-4], "group": group, "track_id": r["track_id"], "artist": r["artist"],
                          "tags": described.replace("|", ", "), "file": f"audio/{name}"})
            made += 1
        print(f"{group}: {made} ({len(groups[group])} parçadan)", flush=True)

    page = (PAGE.replace("__TITLE__", args.title).replace("__INTRO__", args.intro).replace("__KEY__", args.key)
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
    with open(os.path.join(cfg["out_dir"], "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print(f"items={len(items)} errors={len(errors)}")
    for e in errors[:20]:
        print("ERROR", e)


if __name__ == "__main__":
    main()
