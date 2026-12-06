"""Check pitch_change by ear on clips it has never seen: a blind page of fresh validation tracks.

pitch_change was defined after the ratings of harmonik_vurmali_olcum_transformer_main, on the same 50 clips. Here it is
measured with the same settings on validation tracks that no earlier diagnostics or listening test used, in several
conditions: the real tokens of each track and what each Transformer in the config generates for it (with its own tags,
and optionally without tags). The page asks the same three questions (melody, drums, hum; 1-5) and keeps the answer key
outside the page; src/eval/review_harmonic_listening.py joins the ratings with the measures afterwards."""
import argparse
import csv
import gc
import json
import os
import random
import sys

import numpy as np
import pyloudnorm
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.eval.audio_measures import measure  # noqa: E402
from src.eval.transformer_diagnostics import load_transformer, pick_tracks, validation_set  # noqa: E402
from src.experiments import snapshot_code  # noqa: E402
from src.generate.render import TokenRenderer, mel_to_audio  # noqa: E402
from src.models.transformer import generate  # noqa: E402

METRICS = ("pitch_change", "chroma_clarity", "quiet_fraction", "harmonic_ratio", "flatness")

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Melodi Dinlemesi 2</title>
<style>
:root { --bg:#fafaf7; --fg:#1f2328; --muted:#5f6b76; --line:#dcdcd4; --accent:#2f6f5e; --card:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#16191c; --fg:#e7e9ea; --muted:#9aa5af; --line:#30363c; --accent:#6fc2a9; --card:#1e2226; } }
body { margin:0 auto; max-width:860px; padding:16px; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:22px; margin:0 0 4px; }
.intro { color:var(--muted); font-size:14px; margin:12px 0; }
button { font:inherit; padding:6px 12px; border:1px solid var(--accent); background:transparent; color:var(--accent); border-radius:6px; cursor:pointer; }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:10px 0; }
.item.done { border-color:var(--accent); }
.item h2 { font-size:16px; margin:0; }
.row { margin:6px 0; } .q { display:block; color:var(--muted); font-size:14px; }
audio { width:100%; margin:6px 0; }
label { margin-right:12px; white-space:nowrap; display:inline-block; }
input[type=text] { font:inherit; padding:3px 6px; background:transparent; color:inherit; border:1px solid var(--line); border-radius:4px; width:100%; box-sizing:border-box; }
</style></head><body>
<header><h1>Melodi Dinlemesi 2</h1><div><span id="progress"></span> <button id="save">Sonuçları CSV indir</button> <span id="autosave" class="intro"></span></div></header>
<p class="intro">Her parça 30 saniye; hepsi aynı ses seviyesine getirildi. Bazıları gerçek müzik, bazıları modelin ürettiği;
hangisinin hangisi olduğu gizli. Her parçayı baştan sona dinleyip üç soruyu cevapla. Cevaplar bu tarayıcıda otomatik saklanır,
ara verebilirsin; bitince "Sonuçları CSV indir"e bas.</p>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__, KEY = "melody-listening-__NAME__";
const SCALES = {
  melody: ["Melodi / akor ne kadar duyuluyor?", "hiç", "çok net"],
  drums: ["Davul / vuruş sesleri ne kadar baskın?", "hiç yok", "her şeyi bastırıyor"],
  noise: ["Uğultu / hışırtı / gürültü ne kadar var?", "hiç yok", "çok fazla"]};
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
const cards = {};
const complete = s => s && s.melody && s.drums && s.noise;
const progress = document.getElementById("progress");
const update = () => {
  progress.textContent = ITEMS.filter(i => complete(saved[i.id])).length + " / " + ITEMS.length + " tamamlandı";
  ITEMS.forEach(i => cards[i.id].classList.toggle("done", !!complete(saved[i.id])));
  push();
};
// every answer is also sent to the page server (src/eval/listening_server.py), which writes it into the project
// folder; with a plain static server the request fails and the download button remains the way out
function csvText() {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  const fields = ["id", "melody", "drums", "noise", "split_ok", "note"];
  return [fields.join(",")].concat(ITEMS.map(i => fields.map(f => f === "id" ? i.id : (saved[i.id] || {})[f]).map(esc).join(","))).join("\\n");
}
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
const set = (id, field, value) => { saved[id] = {...(saved[id] || {}), [field]: value}; store(); update(); };
function player(src) {
  const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = src;
  au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); }));
  return au;
}
function radios(it, field, low, high) {
  const box = document.createElement("div");
  ["1", "2", "3", "4", "5"].forEach(v => {
    const l = document.createElement("label"), r = document.createElement("input");
    r.type = "radio"; r.name = it.id + field; r.checked = (saved[it.id] || {})[field] === v;
    r.addEventListener("change", () => set(it.id, field, v));
    l.append(r, " " + (v === "1" ? "1 " + low : v === "5" ? "5 " + high : v)); box.appendChild(l);
  });
  return box;
}
const list = document.getElementById("list");
ITEMS.forEach((it, n) => {
  const d = document.createElement("div"); d.className = "item"; cards[it.id] = d;
  const h = document.createElement("h2"); h.textContent = "Parça " + (n + 1);
  d.append(h, player(it.file));
  Object.entries(SCALES).forEach(([field, [q, low, high]]) => {
    const row = document.createElement("div"); row.className = "row";
    const s = document.createElement("span"); s.className = "q"; s.textContent = q;
    row.append(s, radios(it, field, low, high)); d.appendChild(row);
  });
  const note = document.createElement("input"); note.type = "text"; note.placeholder = "Not (isteğe bağlı)";
  note.value = (saved[it.id] || {}).note || "";
  note.addEventListener("input", () => set(it.id, "note", note.value));
  d.appendChild(note); list.appendChild(d);
});
update();
document.getElementById("save").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + csvText()], {type: "text/csv;charset=utf-8"}));
  a.download = "melodi___NAME__.csv"; a.click();
});
</script></body></html>
"""


def fresh_tracks(rows, val_set, cfg, frames, token_dir):
    """tracks_per_style validation tracks per style that the diagnostics did not use as prompts, long enough for the
    clip and with at least one tag for every model (val_set holds each model's tag ids for the same rows)."""
    used = {r["track_id"] for r in pick_tracks(rows, cfg["exclude_diagnostics_per_style"])}
    rng = random.Random(cfg["seed"])
    picked = []
    for style in sorted({r["style"] for r in rows}):
        group = [i for i, r in enumerate(rows) if r["style"] == style and r["track_id"] not in used
                 and all(len(s.tags[i]) > 0 for s in val_set.values())
                 and np.load(os.path.join(token_dir, f"{r['track_id']}.npy"), mmap_mode="r").shape[1] >= frames]
        picked += sorted(rng.sample(group, cfg["tracks_per_style"]))
    return picked, used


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
    device = torch.device("cuda")
    frames = round(cfg["gen_seconds"] * FRAME_RATE)
    sampling = cfg["sampling"]

    configs = {m: torch.load(path, map_location="cpu", weights_only=False)["config"] for m, path in cfg["models"].items()}
    sets = {m: validation_set(c) for m, c in configs.items()}
    rows = next(iter(sets.values()))[0]
    assert all([r["track_id"] for r in s[0]] == [r["track_id"] for r in rows] for s in sets.values())
    token_dir = configs[cfg["renderer_from"]]["data"]["token_dir"]
    assert all(c["data"]["token_dir"] == token_dir for c in configs.values())
    picked, used = fresh_tracks(rows, {m: s[1] for m, s in sets.items()}, cfg, frames, token_dir)
    print(f"{len(picked)} fresh tracks ({len(used)} diagnostics tracks left out): "
          + ", ".join(f"{rows[i]['style']}/{rows[i]['track_id']}" for i in picked), flush=True)

    tokens = {"gercek_tokenler": []}
    for i in picked:
        full = np.load(os.path.join(token_dir, f"{rows[i]['track_id']}.npy"))
        start = max(0, (full.shape[1] - frames) // 2)
        tokens["gercek_tokenler"].append(torch.from_numpy(full[:, start:start + frames].astype(np.int64)))
    for m, path in cfg["models"].items():
        model, state = load_transformer(path, device)
        tags = torch.stack([sets[m][1][3 * i][1] for i in picked]).to(device)
        runs = [("etiketli", tags, sampling["cfg_scale"])]
        if m in cfg.get("unconditional", []):
            runs.append(("etiketsiz", torch.zeros_like(tags), 1))
        for kind, conditions, scale in runs:
            generator = torch.Generator(device=device).manual_seed(cfg["seed"])
            tokens[f"{m}_{kind}"] = list(generate(model, conditions, frames, scale, sampling["temperature"],
                                                  sampling["top_k"], generator,
                                                  state["config"]["train"]["sample_total_seconds"]).cpu())
            print(f"{m}_{kind}: {len(picked)} x {cfg['gen_seconds']}s generated", flush=True)
        del model, state
        gc.collect()
        torch.cuda.empty_cache()
    assert list(tokens) == cfg["conditions"], f"conditions {list(tokens)} != config {cfg['conditions']}"

    renderer = TokenRenderer(configs[cfg["renderer_from"]]["renderer_checkpoint"], device)
    clip_dir, page_dir = os.path.join(out, "kesitler"), os.path.join(out, "dinleme", "sayfa")
    for folder in (clip_dir, os.path.join(page_dir, "audio"), os.path.join(out, "olcumler")):
        os.makedirs(folder, exist_ok=True)
    clips = []
    for condition, group in tokens.items():
        for i, t in zip(picked, group):
            row = rows[i]
            path = os.path.join(clip_dir, f"{row['style']}_{row['track_id']}_{condition}.wav")
            if not os.path.exists(path):
                mel = renderer.render(t.to(device), "renderer", seed=cfg["seed"])
                sf.write(path, mel_to_audio(mel, audio, cfg["griffin_lim_iters"]), audio["sample_rate"], subtype="PCM_16")
            np.save(path[:-4] + ".npy", t.numpy().astype(np.int16))
            clips.append({"condition": condition, "style": row["style"], "track_id": row["track_id"],
                          "source_file": path.replace("\\", "/")})
        print(f"{condition}: {len(group)} clips rendered", flush=True)

    random.Random(cfg["seed"]).shuffle(clips)
    meter = pyloudnorm.Meter(audio["sample_rate"])
    waves = [sf.read(c["source_file"], dtype="float32")[0] for c in clips]
    loudness = [meter.integrated_loudness(w) for w in waves]
    # one level for every clip, low enough that none needs limiting
    ceiling = min(lufs + 20 * np.log10(audio["max_peak"] / np.abs(w).max()) for w, lufs in zip(waves, loudness))
    target = min(audio["target_lufs"], float(ceiling))
    items = []
    for n, (clip, wav, lufs) in enumerate(zip(clips, waves, loudness), 1):
        clip["id"] = f"parca_{n:02d}"
        clip.update(measure(wav, audio["sample_rate"], cfg)[0])
        name = f"{clip['id']}.wav"
        sf.write(os.path.join(page_dir, "audio", name), np.clip(wav * 10 ** ((target - lufs) / 20), -1, 1),
                 audio["sample_rate"], subtype="PCM_16")
        items.append({"id": clip["id"], "file": f"audio/{name}"})
        print(f"{clip['id']} {clip['condition']:<18} change={clip['pitch_change']:.3f} "
              f"clarity={clip['chroma_clarity']:.3f} quiet={clip['quiet_fraction']:.3f}", flush=True)

    clips.sort(key=lambda c: (cfg["conditions"].index(c["condition"]), c["style"]))
    columns = ["id", "condition", "style", "track_id", *METRICS, "source_file"]
    with open(os.path.join(out, "olcumler", "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: c[k] for k in columns} for c in clips)
    summary = {"config": cfg, "lufs": round(target, 2), "tracks": [rows[i]["track_id"] for i in picked],
               "excluded_diagnostics_tracks": sorted(used),
               "per_condition": {c: {m: {"mean": float(np.mean([x[m] for x in clips if x["condition"] == c])),
                                         "std": float(np.std([x[m] for x in clips if x["condition"] == c], ddof=1))}
                                     for m in METRICS} for c in cfg["conditions"]}}
    with open(os.path.join(out, "olcumler", "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "dinleme", "key.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "condition", "style", "track_id", "source_file"])
        writer.writeheader()
        writer.writerows({k: c[k] for k in writer.fieldnames} for c in sorted(clips, key=lambda c: c["id"]))
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__ITEMS__", json.dumps(items)).replace("__NAME__", cfg["name"]))

    for c in cfg["conditions"]:
        s = summary["per_condition"][c]
        print(f"{c:<18} " + "  ".join(f"{m}={s[m]['mean']:.3f}±{s[m]['std']:.3f}" for m in METRICS))
    print(f"{len(clips)} clips -> {page_dir}/index.html")


if __name__ == "__main__":
    main()
