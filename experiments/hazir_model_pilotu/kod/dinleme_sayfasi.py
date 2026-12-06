"""Step 7 of the pretrained-model pilot: the blind listening page (20 groups x 4 conditions, 3 questions per clip).

Groups: the prompts with listening=True (the first 2 per style), shuffled with random.Random(7); inside a group the four
conditions get the letters W X Y Z in random order. Every clip is the 20 s window, 44.1 kHz mono, matched to -20 LUFS
(peak-limited, src/eval/vocoder_comparison.loudness_match). Writes dinleme/sayfa/ (index.html + audio/, the only folder
the listener sees) and dinleme/cevap_anahtari.json. Serve it with
    python src/eval/listening_server.py --page experiments/hazir_model_pilotu/dinleme/sayfa --out experiments/hazir_model_pilotu/dinleme/puanlar_zeynep.csv"""
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CLIPS, CONDITIONS, LISTEN, ROOT, STYLE_TEXT, Log, load_prompts  # noqa: E402

sys.path.insert(0, ROOT)
from src.eval.vocoder_comparison import loudness_match  # noqa: E402

RATE = 44100
QUESTIONS = [("melodi", "Melodi"), ("kalite", "Ses kalitesi"), ("stil", "Stile uygunluk")]

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hazır Model Dinlemesi</title>
<style>
:root { --bg:#fafaf7; --fg:#1f2328; --muted:#5f6b76; --line:#dcdcd4; --card:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#16191c; --fg:#e7e9ea; --muted:#9aa5af; --line:#30363c; --card:#1e2226; } }
body { margin:0 auto; max-width:860px; padding:16px; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:28px 0 8px; }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:8px 0; }
.meta { color:var(--muted); font-size:13px; } audio { width:100%; } label { margin-right:10px; white-space:nowrap; display:inline-block; }
.clip { margin:10px 0 14px; } .q { margin:2px 0; } .q b { display:inline-block; min-width:130px; font-weight:500; }
</style></head><body>
<header><h1>Hazır Model Dinlemesi</h1><div><span id="progress"></span> <span id="autosave" class="meta"></span></div></header>
<p class="meta">Her grupta aynı stil için dört kesit var (W, X, Y, Z); sıraları her grupta rastgele. Her kesiti üç soruda 1–5 puanla.
<b>Melodi:</b> 1 = hiç melodi yok (uğultu, doku), 3 = parça parça, 5 = net, takip edilebilir bir melodi.
<b>Ses kalitesi:</b> 1 = çok bozuk (cızırtı, metalik ses, kopukluk), 5 = temiz, profesyonel kayıt gibi.
<b>Stile uygunluk:</b> grubun başında yazan stile ne kadar uyuyor; 1 = hiç, 5 = tam o stil.
Cevaplar otomatik olarak proje klasörüne kaydedilir.</p>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__;
const QUESTIONS = __QUESTIONS__;
const KEY = "hazir-model-pilotu";
let saved = {}; try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} };
const clips = ITEMS.flatMap(i => i.clips.map(c => i.id + "_" + c.letter));
function csvText() {
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  return [["id"].concat(QUESTIONS.map(q => q[0])).join(",")].concat(clips.map(c =>
    [c].concat(QUESTIONS.map(q => saved[c + "|" + q[0]])).map(esc).join(","))).join("\\n");
}
let timer = null;
function push() { clearTimeout(timer); timer = setTimeout(() => { const st = document.getElementById("autosave");
  fetch("kaydet", {method:"POST", headers:{"Content-Type":"text/csv; charset=utf-8"}, body: csvText()})
    .then(r => { st.textContent = r.ok ? "✓ proje klasörüne kaydedildi" : "otomatik kayıt yapılamadı"; })
    .catch(() => { st.textContent = "otomatik kayıt yok"; }); }, 400); }
const update = () => { document.getElementById("progress").textContent =
  clips.filter(c => QUESTIONS.every(q => saved[c + "|" + q[0]])).length + " / " + clips.length + " kesit tamam"; push(); };
const list = document.getElementById("list");
for (const it of ITEMS) {
  const h = document.createElement("h2"); h.textContent = it.id + " · stil: " + it.style; list.appendChild(h);
  const d = document.createElement("div"); d.className = "item";
  for (const c of it.clips) {
    const key = it.id + "_" + c.letter, box = document.createElement("div"); box.className = "clip";
    const l = document.createElement("div"); l.className = "meta"; l.textContent = c.letter;
    const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = c.file;
    au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); }));
    box.append(l, au);
    for (const [q, label] of QUESTIONS) {
      const row = document.createElement("div"); row.className = "q"; const b = document.createElement("b"); b.textContent = label;
      row.appendChild(b);
      for (const v of [1,2,3,4,5]) { const lab = document.createElement("label"); const r = document.createElement("input");
        r.type = "radio"; r.name = key + "|" + q; r.checked = saved[key + "|" + q] === String(v);
        r.addEventListener("change", () => { saved[key + "|" + q] = String(v); store(); update(); });
        lab.append(r, " " + v); row.appendChild(lab); }
      box.appendChild(row);
    }
    d.appendChild(box);
  }
  list.appendChild(d);
}
update();
</script></body></html>
"""


def main():
    os.chdir(ROOT)
    log = Log()
    page = os.path.join(LISTEN, "sayfa")
    os.makedirs(os.path.join(page, "audio"), exist_ok=True)
    prompts = [p for p in load_prompts() if p["listening"]]
    rng = random.Random(7)
    rng.shuffle(prompts)
    items, key = [], {}
    for n, item in enumerate(prompts, start=1):
        group = f"grup{n:02d}"
        order = list(CONDITIONS)
        rng.shuffle(order)
        clips = []
        for letter, cond in zip("WXYZ", order):
            wav, _ = librosa.load(os.path.join(CLIPS, cond, f"{item['clip']}.wav"), sr=RATE, mono=True)
            sf.write(os.path.join(page, "audio", f"{group}_{letter}.wav"), loudness_match(wav.astype(np.float32), RATE),
                     RATE, subtype="PCM_16")
            clips.append({"letter": letter, "file": f"audio/{group}_{letter}.wav"})
            key[f"{group}_{letter}"] = {"condition": cond, "clip": item["clip"], "track_id": item["track_id"],
                                        "style": item["style"]}
        items.append({"id": group, "style": STYLE_TEXT[item["style"]], "clips": clips})
    html = PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)).replace(
        "__QUESTIONS__", json.dumps(QUESTIONS, ensure_ascii=False))
    with open(os.path.join(page, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(LISTEN, "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    log(f"dinleme: {len(items)} groups x {len(CONDITIONS)} clips -> dinleme/sayfa (key in dinleme/cevap_anahtari.json)")


if __name__ == "__main__":
    main()
