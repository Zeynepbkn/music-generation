"""acik_ortuk_karsilastirma §4: the blind listening pages (2 sessions x 15 groups x 5 clips).

Groups (ortak.listening_groups) are put in page order with random.Random(101); inside every group the five conditions
(gercek, seslestirici, zincir, v2b, sifirdan) get the letters V W X Y Z in random order from the same generator.
Page groups 1-15 -> oturum1, 16-30 -> oturum2. Every clip: 20 s, 44.1 kHz mono, matched to -20 LUFS
(src/eval/vocoder_comparison.loudness_match, as every earlier page).
Per group the page first asks ONLY melody for all five clips; the quality part of the group opens after the five
melody answers (on_kayit §4). Scales are written on the page. No style question (on_kayit §9). Answers: CSV id,melodi,kalite.
Writes dinleme/oturum<k>/sayfa/ (index.html + audio/, the only folders the listener sees) and dinleme/cevap_anahtari.json.
Project environment:
    python experiments/acik_ortuk_karsilastirma/kod/dinleme_sayfasi.py
Serve (one session at a time):
    python src/eval/listening_server.py --page experiments/acik_ortuk_karsilastirma/dinleme/oturum1/sayfa --out experiments/acik_ortuk_karsilastirma/dinleme/puanlar_zeynep_oturum1.csv --port 8611
    python src/eval/listening_server.py --page experiments/acik_ortuk_karsilastirma/dinleme/oturum2/sayfa --out experiments/acik_ortuk_karsilastirma/dinleme/puanlar_zeynep_oturum2.csv --port 8611"""
import argparse
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CONDITIONS, EXP, LISTEN, LISTEN_CLIPS, PAGE_SEED, ROOT, Log, listening_groups  # noqa: E402

sys.path.insert(0, ROOT)
from src.eval.vocoder_comparison import loudness_match  # noqa: E402

RATE = 44100
LETTERS = "VWXYZ"
SESSIONS = 2
STYLE_TEXT = {"ambient": "Ambient", "chillout": "Chillout", "classical": "Klasik", "easylistening": "Hafif müzik",
              "electronic": "Elektronik", "jazz": "Caz", "lofi": "Lo-fi", "newage": "New age",
              "other": "Diğer (enstrümantal)", "soundtrack": "Film müziği"}
SCALES = {  # on_kayit §4
    "melodi": ["takip edilebilir melodi yok", "arada kısa melodi parçaları", "melodi parçaları var ama dağınık",
               "çoğunlukla takip edilebilir melodi", "tutarlı, takip edilebilir melodi"],
    "kalite": ["çok bozuk / gürültülü", "", "belirgin kusurlar var", "", "temiz, kusursuz"],
}

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#fafaf7; --fg:#1f2328; --muted:#5f6b76; --line:#dcdcd4; --card:#fff; --accent:#2f6fb2; }
@media (prefers-color-scheme: dark) { :root { --bg:#16191c; --fg:#e7e9ea; --muted:#9aa5af; --line:#30363c; --card:#1e2226; --accent:#7fb2ea; } }
body { margin:0 auto; max-width:880px; padding:16px; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:30px 0 8px; } h3 { font-size:15px; margin:10px 0 4px; color:var(--accent); }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:8px 0; }
.meta { color:var(--muted); font-size:13px; } audio { width:100%; } label { margin-right:10px; white-space:nowrap; display:inline-block; }
.clip { margin:8px 0 12px; } .q { margin:2px 0; } .q b { display:inline-block; min-width:120px; font-weight:500; }
.locked { color:var(--muted); font-style:italic; } table.scale { border-collapse:collapse; font-size:13px; margin:6px 0 10px; }
table.scale td, table.scale th { border:1px solid var(--line); padding:2px 6px; text-align:left; }
</style></head><body>
<header><h1>__TITLE__</h1><div><span id="progress"></span> <span id="autosave" class="meta"></span></div></header>
<p class="meta">Her grupta aynı stil için beş kesit var (V, W, X, Y, Z); sıraları her grupta rastgele. Kulaklıkla dinle.
Her grupta <b>önce yalnızca melodiyi</b> puanla; beş kesitin melodisi puanlanınca aynı grubun <b>ses kalitesi</b>
bölümü açılır. Kesitleri istediğin kadar tekrar dinleyebilirsin. Cevaplar otomatik olarak proje klasörüne kaydedilir.</p>
<table class="scale">__SCALES__</table>
<main id="list"></main>
<script>
const ITEMS = __ITEMS__;
const QUESTIONS = [["melodi","Melodi"],["kalite","Ses kalitesi"]];
const KEY = "__KEY__";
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
function player(file) { const au = document.createElement("audio"); au.controls = true; au.preload = "none"; au.src = file;
  au.addEventListener("play", () => document.querySelectorAll("audio").forEach(a => { if (a !== au) a.pause(); })); return au; }
function radios(key, q, label, onchange) { const row = document.createElement("div"); row.className = "q";
  const b = document.createElement("b"); b.textContent = label; row.appendChild(b);
  for (const v of [1,2,3,4,5]) { const lab = document.createElement("label"); const r = document.createElement("input");
    r.type = "radio"; r.name = key + "|" + q; r.checked = saved[key + "|" + q] === String(v);
    r.addEventListener("change", () => { saved[key + "|" + q] = String(v); store(); onchange(); });
    lab.append(r, " " + v); row.appendChild(lab); } return row; }
const parts = [];
function refresh() {
  for (const p of parts) { const open = p.item.clips.every(c => saved[p.item.id + "_" + c.letter + "|melodi"]);
    p.lock.style.display = open ? "none" : ""; p.body.style.display = open ? "" : "none"; }
  document.getElementById("progress").textContent =
    clips.filter(c => QUESTIONS.every(q => saved[c + "|" + q[0]])).length + " / " + clips.length + " kesit tamam";
  push();
}
const list = document.getElementById("list");
for (const it of ITEMS) {
  const h = document.createElement("h2"); h.textContent = it.id + " · stil: " + it.style; list.appendChild(h);
  const d = document.createElement("div"); d.className = "item";
  const h1 = document.createElement("h3"); h1.textContent = "1. Melodi"; d.appendChild(h1);
  for (const c of it.clips) { const key = it.id + "_" + c.letter, box = document.createElement("div"); box.className = "clip";
    const l = document.createElement("div"); l.className = "meta"; l.textContent = c.letter;
    box.append(l, player(c.file), radios(key, "melodi", "Melodi", refresh)); d.appendChild(box); }
  const h2 = document.createElement("h3"); h2.textContent = "2. Ses kalitesi"; d.appendChild(h2);
  const lock = document.createElement("div"); lock.className = "locked";
  lock.textContent = "Önce bu gruptaki beş kesitin melodisini puanla."; d.appendChild(lock);
  const body = document.createElement("div");
  for (const c of it.clips) { const key = it.id + "_" + c.letter, box = document.createElement("div"); box.className = "clip";
    const l = document.createElement("div"); l.className = "meta"; l.textContent = c.letter;
    box.append(l, player(c.file), radios(key, "kalite", "Ses kalitesi", refresh));
    body.appendChild(box); }
  d.appendChild(body); parts.push({item: it, lock, body}); list.appendChild(d);
}
refresh();
</script></body></html>
"""


def scale_table():
    rows = ["<tr><th>Puan</th><th>Melodi</th><th>Ses kalitesi</th></tr>"]
    for v in range(5):
        rows.append(f"<tr><td>{v + 1}</td>" + "".join(f"<td>{SCALES[q][v]}</td>" for q in ("melodi", "kalite"))
                    + "</tr>")
    return "".join(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kesitler", default=LISTEN_CLIPS, help="code test only: another clip folder")
    p.add_argument("--cikti", default=LISTEN, help="code test only: another output folder")
    p.add_argument("--limit", type=int, help="code test only: first N groups")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        groups = listening_groups(yaml.safe_load(f)["styles"])[:args.limit]
    missing = [os.path.join(args.kesitler, c, f"{g['name']}.wav") for g in groups for c in CONDITIONS
               if not os.path.exists(os.path.join(args.kesitler, c, f"{g['name']}.wav"))]
    if missing:
        raise SystemExit(f"dinleme_sayfasi: {len(missing)} clips missing, e.g. {missing[0]}")
    rng = random.Random(PAGE_SEED)
    order = list(groups)
    rng.shuffle(order)
    per = -(-len(order) // SESSIONS)
    key = {}
    for s in range(SESSIONS):
        chunk = order[s * per:(s + 1) * per]
        if not chunk:
            continue
        page = os.path.join(args.cikti, f"oturum{s + 1}", "sayfa")
        os.makedirs(os.path.join(page, "audio"), exist_ok=True)
        items = []
        for g in chunk:
            n = order.index(g) + 1
            gid = f"grup{n:02d}"
            conds = list(CONDITIONS)
            rng.shuffle(conds)
            clips = []
            for letter, cond in zip(LETTERS, conds):
                wav, _ = librosa.load(os.path.join(args.kesitler, cond, f"{g['name']}.wav"), sr=RATE, mono=True)
                sf.write(os.path.join(page, "audio", f"{gid}_{letter}.wav"),
                         loudness_match(wav.astype(np.float32), RATE), RATE, subtype="PCM_16")
                clips.append({"letter": letter, "file": f"audio/{gid}_{letter}.wav"})
                key[f"{gid}_{letter}"] = {"condition": cond, "group": g["name"], "session": s + 1, "style": g["style"],
                                          "seed": g["seed"], "notes_track": g["notes_track"], "ref_track": g["ref_track"]}
            items.append({"id": gid, "style": STYLE_TEXT[g["style"]], "clips": clips})
        title = f"Açık / Örtük Karşılaştırma Dinlemesi · Oturum {s + 1}"
        html = (PAGE.replace("__TITLE__", title).replace("__KEY__", f"acik-ortuk-oturum{s + 1}")
                .replace("__SCALES__", scale_table()).replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
        with open(os.path.join(page, "index.html"), "w", encoding="utf-8") as f:
            f.write(html)
        log(f"dinleme_sayfasi: oturum{s + 1}: {len(items)} groups x {len(CONDITIONS)} clips -> "
            f"{os.path.relpath(page, EXP)}")
    with open(os.path.join(args.cikti, "cevap_anahtari.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)


if __name__ == "__main__":
    main()
