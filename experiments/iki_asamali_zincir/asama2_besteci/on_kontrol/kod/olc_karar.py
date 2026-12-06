"""Stage 2 pre-check (../on_kayit.md §3-§4), project environment: note following F1 / chroma r of every condition
against its own input roll, then the pre-registered decisions. Needs ../olcumler/pq.csv from uret_pq.py.
Writes ../olcumler/{nota_takibi_kesitler.csv, sonuc.json, sonuc.md}. Project root:
    python -X utf8 experiments/iki_asamali_zincir/asama2_besteci/on_kontrol/kod/olc_karar.py"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OK = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(OK, "..", "..", "asama1_seslestirici", "kod"))
sys.path.insert(0, HERE)
from melodi_olc import chroma  # noqa: E402
from nota_rulosu import pool, transcribe  # noqa: E402
from ortak import CUT, LATENT_FPS, MEASURE_CLIPS, MEASURES, ROOT  # noqa: E402
from on_ortak import CONDITIONS, SHIFTS, altered_roll, log  # noqa: E402


def following(note, roll_u8, track):
    frames = int(round((CUT[1] - CUT[0]) * LATENT_FPS))
    first = int(CUT[0] * LATENT_FPS)
    target = roll_u8[first:first + frames].astype(np.float32) / 255.0
    got = pool(note, frames).astype(np.float32) / 255.0
    a, b = got > 0.3, target > 0.3
    tp, fp, fn = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    ca, cb = chroma(got).ravel(), chroma(target).ravel()
    r = float(np.corrcoef(ca, cb)[0, 1]) if ca.std() > 0 and cb.std() > 0 else 0.0
    return f1, r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, help="code test only: first N tracks")
    p.add_argument("--cikti", default=OK, help="code test only: another output root")
    args = p.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    from src.data.basic_pitch_backend import load_labeler
    labeler = load_labeler()
    with open(os.path.join(MEASURES, "olcum_parcalari.json"), encoding="utf-8") as f:
        tracks = json.load(f)[:args.limit]
    pq = {}
    with open(os.path.join(args.cikti, "olcumler", "pq.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pq[(r["condition"], r["clip"])] = float(r["PQ"])
    rows = []
    for condition in ["taban"] + CONDITIONS:
        root = os.path.join(MEASURE_CLIPS, "seslestirici") if condition == "taban" else os.path.join(args.cikti, "kesitler", condition)
        for m in tracks:
            roll = altered_roll(m["track_id"], "tekrar" if condition == "taban" else condition)
            f1, r = following(transcribe(os.path.join(root, f"{m['name']}.wav"), labeler), roll, m["track_id"])
            rows.append({"condition": condition, "clip": m["name"], "f1": f1, "kroma_r": r, "PQ": pq[(condition, m["name"])]})
        c = [x for x in rows if x["condition"] == condition]
        log(f"on_kontrol: {condition}: F1 {np.mean([x['f1'] for x in c]):.3f}, kroma r {np.mean([x['kroma_r'] for x in c]):.3f}, "
            f"PQ {np.mean([x['PQ'] for x in c]):.3f}")
    with open(os.path.join(args.cikti, "olcumler", "nota_takibi_kesitler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def values(condition, key):
        return np.array([x[key] for x in rows if x["condition"] == condition])

    n = len(tracks)
    band = {k: float(2 * np.std(values("tekrar", k) - values("taban", k), ddof=1) / np.sqrt(n)) for k in ("f1", "PQ")}
    summary = {}
    for condition in ["taban"] + CONDITIONS:
        s = {k: float(values(condition, k).mean()) for k in ("f1", "kroma_r", "PQ")}
        s["guvenli"] = all(s[k] >= values("taban", k).mean() - band[k] for k in ("f1", "PQ"))
        summary[condition] = s
    safe = lambda shift: summary[f"kaydir_{shift:+d}"]["guvenli"]  # noqa: E731
    k_max = 0
    for k in sorted({abs(s) for s in SHIFTS}):
        if safe(k) and safe(-k):
            k_max = k
        else:
            break
    transposition = {6: "12 ton (−5…+6)", 4: "±4", 2: "±2", 0: "transpozisyon yok"}[k_max]
    roll_form = ("keskin nota temsilleri de açılır" if summary["keskin"]["guvenli"]
                 else "besteci yumuşak rulo üretmeli")
    result = {"tracks": n, "band_2SE": band, "conditions": summary, "K": k_max,
              "karar_1_transpozisyon": transposition, "karar_2_rulo": roll_form,
              "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(args.cikti, "olcumler", "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    lines = ["# Ön kontrol sonucu (on_kayit.md §4)", "",
             f"Parça: {n}. Gürültü bandı (2·SE, tekrar − taban): F1 {band['f1']:.4f}, PQ {band['PQ']:.4f}.", "",
             "| Koşul | F1 | Kroma r | PQ | Güvenli |", "|---|---|---|---|---|"]
    lines += [f"| {c} | {s['f1']:.3f} | {s['kroma_r']:.3f} | {s['PQ']:.3f} | {'evet' if s['guvenli'] else 'hayır'} |"
              for c, s in summary.items()]
    lines += ["", f"- **Karar 1, transpozisyon:** {transposition} (K = {k_max})", f"- **Karar 2, rulo biçimi:** {roll_form}"]
    with open(os.path.join(args.cikti, "olcumler", "sonuc.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"on_kontrol: decision K={k_max} -> {transposition}; keskin -> {roll_form}")


if __name__ == "__main__":
    main()
