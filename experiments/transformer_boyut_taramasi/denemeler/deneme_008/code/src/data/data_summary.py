"""Write data/manifests/veri_ozeti.json: what is in each split (tracks, hours, styles, sources) and which listening rounds
added train data. Re-run after every data addition (after split_dataset.py). The sealed seal.json is never touched."""
import argparse
import collections
import csv
import json
import os
import time

# listening round -> (downloads CSV, ratings folder); a track counts for a round when its downloads CSV lists it
ROUNDS = {
    "jamendo_notr_1": ("data/manifests/jamendo_neutral_downloads.csv", "experiments/veri_kontrolleri/jamendo_notr_dinleme"),
    "jamendo_notr_2": ("data/manifests/jamendo_neutral2_downloads.csv", "experiments/veri_kontrolleri/jamendo_notr_dinleme_2"),
    "jamendo_notr_3": ("data/manifests/jamendo_neutral3_downloads.csv", "experiments/veri_kontrolleri/jamendo_notr_dinleme_3"),
    "jamendo_notr_4": ("data/manifests/jamendo_neutral4_downloads.csv", "experiments/veri_kontrolleri/jamendo_notr_dinleme_4"),
    "jamendo_etnik": ("data/manifests/jamendo_ethno_downloads.csv", "experiments/veri_kontrolleri/jamendo_ethno_dinleme"),
    "jamendo_notr_5": ("data/manifests/jamendo_neutral5_downloads.csv", "experiments/veri_kontrolleri/jamendo_notr_dinleme_5"),
    "jamendo_notr_6": ("data/manifests/jamendo_neutral6_downloads.csv", "experiments/veri_kontrolleri/jamendo_notr_dinleme_6"),
    "jamendo_reggae": ("data/manifests/jamendo_reggae_downloads.csv", "experiments/veri_kontrolleri/jamendo_notr_dinleme_6"),
    "jamendo_ukulele": ("data/manifests/jamendo_ukulele_downloads.csv", "experiments/veri_kontrolleri/jamendo_ukulele_dinleme"),
    "jamendo_notr_7": ("data/manifests/jamendo_neutral7_downloads.csv", "experiments/veri_kontrolleri/jamendo_notr_dinleme_7"),
    "fma": ("data/manifests/fma_downloads.csv", "experiments/veri_kontrolleri/fma_dinleme"),
}


def hours(rows):
    return round(sum(float(r["duration"] or 0) for r in rows) / 3600, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/tracks.csv")
    p.add_argument("--output", default="data/manifests/veri_ozeti.json")
    args = p.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    train = split["train"]
    summary = {
        "updated": time.strftime("%Y-%m-%d %H:%M"),
        "manifest": args.manifest,
        "note": "Saatler ham parça süresi (sessiz bölümler kırpılmadan). Validation ve test 2026-11-05'ten beri mühürlü "
                "(data/manifests/sealed/seal.json); yeni veri yalnız train'e girer.",
        "splits": {s: {"tracks": len(v), "hours": hours(v), "artists": len({r["artist"] for r in v})} for s, v in split.items()},
        "not_used": {"tracks": sum(1 for r in rows if not r["split"]),
                     "reasons": dict(collections.Counter(r["exclude_reason"] or "secilmedi" for r in rows if not r["split"]))},
        "train_by_style": {}, "train_by_source": {}, "listening_rounds": {},
    }
    reference = collections.Counter(r["style"] for r in split["validation"] + split["test"])
    sealed_n = len(split["validation"]) + len(split["test"])
    for style in sorted({r["style"] for r in train}):
        part = [r for r in train if r["style"] == style]
        summary["train_by_style"][style] = {"tracks": len(part), "hours": hours(part),
                                            "share": round(len(part) / len(train), 4),
                                            "sealed_share": round(reference[style] / sealed_n, 4)}
    for source in sorted({r["source"] for r in train}):
        part = [r for r in train if r["source"] == source]
        summary["train_by_source"][source] = {"tracks": len(part), "hours": hours(part)}
    in_train = {r["track_id"] for r in train}
    for name, (downloads, folder) in ROUNDS.items():
        if not os.path.exists(downloads):
            continue
        with open(downloads, encoding="utf-8") as f:
            listed = list(csv.DictReader(f))
        added = [r for r in listed if r["track_id"] in in_train]
        summary["listening_rounds"][name] = {"listened_folder": folder, "candidates": len(listed),
                                             "added_to_train": len(added), "hours_added": hours(added),
                                             "by_style": dict(collections.Counter(r["style"] for r in added))}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in ("splits", "train_by_source")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
