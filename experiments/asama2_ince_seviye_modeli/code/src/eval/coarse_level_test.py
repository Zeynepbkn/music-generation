"""Does the coarse RVQ level carry the melody? A no-training test before building a coarse-to-fine Transformer.

For validation tracks (--per-style per style), the middle --seconds of the real VQ-VAE tokens, in three versions:
  gercek        all 4 levels real                                          (upper bound: the token chain itself)
  kaba_gercek   level 0 real, levels 1-3 sampled by the Transformer        (forced=level 0, the track's style tag)
  uretilen      all levels sampled by the Transformer, same style and seed  (today's system)
All three go through the flow renderer and the Vocos vocoder. If kaba_gercek keeps the melody of gercek while uretilen
loses it, the melody lives in level 0 and the Transformer's weak point is generating level 0: a coarse-to-fine model
(first level 0, then levels 1-3) is worth building. If kaba_gercek loses it too, it is not.

Measured on every clip with audio_measures (pitch_change, chroma_clarity, quiet_fraction; checked by ear earlier),
paired Wilcoxon tests in olcumler/ozet.json. A blind page (dinleme/sayfa) plays the three versions of --listen-per-style
tracks per style under shuffled letters and asks for a 1-5 "melody is audible" rating; the key is in dinleme/.
"""
import argparse
import collections
import csv
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.eval.audio_measures import MELODY, measure  # noqa: E402
from src.eval.vocoder_comparison import loudness_match  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

CONDITIONS = ("gercek", "kaba_gercek", "uretilen")

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Melodi Testi</title>
<style>
:root { --bg:#fafaf7; --fg:#1f2328; --muted:#5f6b76; --line:#dcdcd4; --card:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#16191c; --fg:#e7e9ea; --muted:#9aa5af; --line:#30363c; --card:#1e2226; } }
body { margin:0 auto; max-width:860px; padding:16px; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:28px 0 8px; }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:8px 0; }
.meta { color:var(--muted); font-size:13px; } audio { width:100%; } label { margin-right:10px; white-space:nowrap; display:inline-block; }
.clip { margin:8px 0; }
</style></head><body>
<header><h1>Melodi Testi</h1><div><span id="progress"></span> <span id="autosave" class="meta"></span></div></header>
<p class="meta">Her grupta aynı stilden üç kesit var (X, Y, Z); sıraları her grupta rastgele. Her birini ayrı ayrı puanla:
<b>melodi ne kadar duyuluyor?</b> 1 = hiç melodi yok (uğultu, doku), 3 = parça parça melodi var, 5 = net, takip edilebilir
bir melodi. Ses kalitesine değil, melodinin varlığına odaklan. Cevaplar otomatik olarak proje klasörüne kaydedilir.</p>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "coarse-level-test";
let saved = {}; try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
const clips = ITEMS.flatMap(i => i.clips.map(c => i.id + "_" + c.letter));
function csvText() {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  return [["id","melodi"].join(",")].concat(clips.map(c => [c, saved[c]].map(esc).join(","))).join("\\n");
}
let timer = null;
function push() { clearTimeout(timer); timer = setTimeout(() => { const st = document.getElementById("autosave");
  fetch("kaydet", {method:"POST", headers:{"Content-Type":"text/csv; charset=utf-8"}, body: csvText()})
    .then(r => { st.textContent = r.ok ? "✓ proje klasörüne kaydedildi" : "otomatik kayıt yapılamadı"; })
    .catch(() => { st.textContent = "otomatik kayıt yok"; }); }, 400); }
const update = () => { document.getElementById("progress").textContent =
  clips.filter(c => saved[c]).length + " / " + clips.length + " kesit puanlandı"; push(); };
const list = document.getElementById("list");
for (const it of ITEMS) {
  const h = document.createElement("h2"); h.textContent = it.id + " · " + it.style; list.appendChild(h);
  const d = document.createElement("div"); d.className = "item";
  for (const c of it.clips) {
    const key = it.id + "_" + c.letter, box = document.createElement("div"); box.className = "clip";
    const l = document.createElement("div"); l.className = "meta"; l.textContent = c.letter;
    const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = c.file;
    au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); }));
    const q = document.createElement("div"); q.append("Melodi: ");
    for (const v of [1,2,3,4,5]) { const lab = document.createElement("label"); const r = document.createElement("input");
      r.type = "radio"; r.name = key; r.checked = saved[key] === String(v);
      r.addEventListener("change", () => { saved[key] = String(v); store(); update(); });
      lab.append(r, " " + v); q.appendChild(lab); }
    box.append(l, au, q); d.appendChild(box);
  }
  list.appendChild(d);
}
update();
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="experiments/transformer_style10/checkpoints/best.pt")
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--token-dir", default="data/cache/tokens/vqvae_rvq4_x4_main")
    p.add_argument("--per-style", type=int, default=4)
    p.add_argument("--listen-per-style", type=int, default=2)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--out-dir", default="experiments/kaba_seviye_testi_transformer_style10")
    args = p.parse_args()

    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg, tcfg = state["config"], state["config"]["train"]
    model = MusicTransformer(cfg["model"], len(cfg["tag_vocab"])).to(device).eval()
    model.load_state_dict(state["model"])
    renderer = TokenRenderer(cfg["renderer_checkpoint"], device)
    vocos = VocosVocoder(device=device)
    sr = 22050
    frames = round(args.seconds * FRAME_RATE)

    rng = random.Random(args.seed)
    by_style = collections.defaultdict(list)
    for r in sorted(load_split(args.manifest, "validation"), key=lambda r: r["track_id"]):
        by_style[r["style"]].append(r)
    picked = [r for s in sorted(by_style) for r in rng.sample(by_style[s], min(args.per_style, len(by_style[s])))]
    real = []
    for r in picked:
        t = np.load(os.path.join(args.token_dir, f"{r['track_id']}.npy")).astype(np.int64)
        start = max(0, (t.shape[1] - frames) // 2)
        real.append(torch.from_numpy(t[:, start:start + frames]))
    real = torch.stack(real).to(device)
    tags = torch.cat([tag_ids([f"genre:{r['style']}"], cfg["tag_vocab"], cfg["data"]["max_tags"]) for r in picked]).to(device)
    print(f"tracks={len(picked)} frames={frames} sampling cfg={tcfg['cfg_scale']} T={tcfg['temperature']} "
          f"top_k={tcfg['top_k']}", flush=True)

    tokens = {"gercek": real}
    for name, forced in (("kaba_gercek", real[:, :1]), ("uretilen", None)):
        out = []
        for i in range(0, len(picked), args.batch):
            gen = torch.Generator(device=device).manual_seed(args.seed + i)
            out.append(generate(model, tags[i:i + args.batch], frames, tcfg["cfg_scale"], tcfg["temperature"], tcfg["top_k"],
                                gen, args.seconds, forced=None if forced is None else forced[i:i + args.batch]))
        tokens[name] = torch.cat(out)
        print(f"{name} generated", flush=True)
    assert torch.equal(tokens["kaba_gercek"][:, 0], real[:, 0])

    audio_dir = os.path.join(args.out_dir, "kesitler")
    os.makedirs(audio_dir, exist_ok=True)
    rows = []
    for i, r in enumerate(picked):
        row = {"clip": f"{r['style']}_{i % args.per_style + 1:02d}", "track_id": r["track_id"], "style": r["style"]}
        for name in CONDITIONS:
            wav = vocos(renderer.render(tokens[name][i], "renderer", seed=args.seed))
            sf.write(os.path.join(audio_dir, f"{row['clip']}_{name}.wav"), wav, sr, subtype="PCM_16")
            values, _, _ = measure(wav, sr)
            row.update({f"{name}_{k}": values[k] for k in MELODY})
            if name != "gercek":
                row[f"{name}_level_match"] = [float((tokens[name][i, q] == real[i, q]).float().mean()) for q in range(4)]
        rows.append(row)
        print(row["clip"], {k: round(v, 3) for k, v in row.items() if k.endswith("pitch_change")}, flush=True)

    os.makedirs(os.path.join(args.out_dir, "olcumler"), exist_ok=True)
    with open(os.path.join(args.out_dir, "olcumler", "kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, [k for k in rows[0] if not k.endswith("level_match")], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = {"checkpoint": args.checkpoint, "tracks": len(rows), "seconds": args.seconds,
               "level_match_kaba_gercek": np.mean([r["kaba_gercek_level_match"] for r in rows], axis=0).tolist(),
               "level_match_uretilen": np.mean([r["uretilen_level_match"] for r in rows], axis=0).tolist()}
    for k in MELODY:
        vals = {c: np.array([r[f"{c}_{k}"] for r in rows]) for c in CONDITIONS}
        summary[k] = {"mean": {c: float(v.mean()) for c, v in vals.items()},
                      "p_kaba_vs_gercek": float(wilcoxon(vals["kaba_gercek"], vals["gercek"]).pvalue),
                      "p_kaba_vs_uretilen": float(wilcoxon(vals["kaba_gercek"], vals["uretilen"]).pvalue),
                      "p_uretilen_vs_gercek": float(wilcoxon(vals["uretilen"], vals["gercek"]).pvalue)}
    with open(os.path.join(args.out_dir, "olcumler", "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in MELODY}, indent=2), flush=True)

    page_dir = os.path.join(args.out_dir, "dinleme", "sayfa")
    os.makedirs(os.path.join(page_dir, "audio"), exist_ok=True)
    items, key, n = [], {}, 0
    for style in sorted(by_style):
        for row in [r for r in rows if r["style"] == style][:args.listen_per_style]:
            n += 1
            item = f"grup{n:02d}"
            order = list(CONDITIONS)
            rng.shuffle(order)
            clips = []
            for letter, cond in zip("XYZ", order):
                wav, _ = sf.read(os.path.join(audio_dir, f"{row['clip']}_{cond}.wav"), dtype="float32")
                sf.write(os.path.join(page_dir, "audio", f"{item}_{letter}.wav"), loudness_match(wav, sr), sr, subtype="PCM_16")
                clips.append({"letter": letter, "file": f"audio/{item}_{letter}.wav"})
                key[f"{item}_{letter}"] = {"condition": cond, "clip": row["clip"], "track_id": row["track_id"]}
            items.append({"id": item, "style": style, "clips": clips})
    with open(os.path.join(page_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
    with open(os.path.join(args.out_dir, "dinleme", "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    print(f"listening groups={len(items)} -> {page_dir}")


if __name__ == "__main__":
    main()
