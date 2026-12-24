"""A3: the trained synthesizer on corrupted real piano rolls (inference only). Every condition uses the seed of the
track's original clip, so clips are paired with kesitler/olcum/seslestirici. Notes are edited on the soft roll: the run
above 0.3 plus one frame on each side is lifted out (the cells fall to the key's background) and put back elsewhere.
  sahte    every note lifted out and put back unchanged (control for the editing itself)
  sil25/50 25 / 50 % of the notes removed
  zaman50/100  every onset moved by a Gaussian of 50 / 100 ms standard deviation
  perde25/50   25 / 50 % of the notes moved by 1 or 2 semitones up or down
ACE environment: tools/acestep_env/Scripts/python experiments/revizyon_analizleri/kod/bozuk_uret.py --parca 0/2"""
import argparse
import os
import zlib

import numpy as np
import soundfile as sf
from ortak_r import (ANA, BOZUK, BOZUK_RULO, CONDITIONS_A3, ROOT, THR, a3_jobs, roll_file, runs, window_start)


def corrupt(roll, cond, rng):
    if cond.startswith("sil") or cond.startswith("perde"):
        share = int(cond[-2:]) / 100
    ev = runs(roll)
    out = roll.copy()
    low = np.where(roll <= THR, roll, np.nan)
    floor = np.nan_to_num(np.nanmedian(low, axis=0), nan=0.05)
    patches = []
    for a, b, k in ev:
        a0, b0 = max(0, a - 1), min(len(roll), b + 1)
        patches.append((a0, b0, k, roll[a0:b0, k].copy()))
    for a0, b0, k, _ in patches:
        out[a0:b0, k] = np.minimum(out[a0:b0, k], floor[k])
    chosen = np.zeros(len(ev), bool)
    if cond.startswith(("sil", "perde")):
        chosen[rng.permutation(len(ev))[:round(share * len(ev))]] = True
    for i, (a0, b0, k, p) in enumerate(patches):
        shift, key = 0, k
        if cond.startswith("sil") and chosen[i]:
            continue
        if cond.startswith("zaman"):
            shift = int(round(rng.normal(0, int(cond[5:]) / 1000) * 25))
        if cond.startswith("perde") and chosen[i]:
            key = int(np.clip(k + rng.choice([-2, -1, 1, 2]), 0, 87))
        a1 = int(np.clip(a0 + shift, 0, len(roll) - len(p)))
        out[a1:a1 + len(p), key] = np.maximum(out[a1:a1 + len(p), key], p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parca", default="0/1")
    ap.add_argument("--sinama", action="store_true", help="check of the batch sampling")
    args = ap.parse_args()
    i, n = map(int, args.parca.split("/"))
    os.chdir(ROOT)
    import torch
    from uret import Systems
    todo = [(c, j) for c in CONDITIONS_A3 for j in a3_jobs()][i::n]
    gen = Systems()
    del gen.bes, gen.v2b  # only the synthesizer and the VAE are needed
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    def batch(items):
        """gen.render for several clips at once; every clip keeps the noise of its own seed."""
        cfg = gen.cfg1["sample"]
        ch = gen.cfg1["model"]["latent_channels"]
        x = torch.cat([torch.randn(1, 750, ch, device="cuda", generator=gen.gen(j["seed"])) for _, j, _ in items])
        st = torch.tensor([gen.styles.index(j["style"]) for _, j, _ in items], device="cuda")
        roll = torch.from_numpy(np.stack([r for *_, r in items]).astype(np.float32) / 255).cuda()
        b, null = len(items), torch.full_like(st, gen.ses.n_styles)
        keep = torch.arange(2 * b, device="cuda") < b
        with torch.no_grad():
            for k in range(cfg["steps"]):
                t = torch.full((2 * b,), k / cfg["steps"], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v = gen.ses(torch.cat([x, x]), t, torch.cat([st, null]), torch.cat([roll, roll]), keep).float()
                vc, vu = v.chunk(2)
                x = x + (vu + cfg["cfg_scale"] * (vc - vu)) / cfg["steps"]
        return [gen.decode_cut(z * gen.std + gen.mean) for z in x]

    if args.sinama:  # batch sampling must reproduce the stored one-by-one clips of the main experiment
        js = a3_jobs()[::17]
        rolls = []
        for j in js:
            s = window_start(j["name"])
            rolls.append(np.asarray(np.load(roll_file(j["name"]), mmap_mode="r")[s:s + 750]))
        for j, y in zip(js, batch([("", j, r) for j, r in zip(js, rolls)])):
            y0, _ = sf.read(os.path.join(ANA, "kesitler", "olcum", "seslestirici", f"{j['name']}.wav"))
            print(j["name"], "r = %.5f" % np.corrcoef(y0, y)[0, 1])
        return
    todo = [(c, j) for c, j in todo if not os.path.exists(os.path.join(BOZUK, c, f"{j['name']}.wav"))]
    for k in range(0, len(todo), 10):
        items = []
        for c, j in todo[k:k + 10]:
            s = window_start(j["name"])
            roll = np.asarray(np.load(roll_file(j["name"]), mmap_mode="r")[s:s + 750], np.float32) / 255
            rng = np.random.default_rng(zlib.crc32(f"{c}{j['name']}".encode()))
            r8 = np.round(corrupt(roll, c, rng) * 255).astype(np.uint8)
            for d in (BOZUK, BOZUK_RULO):
                os.makedirs(os.path.join(d, c), exist_ok=True)
            np.save(os.path.join(BOZUK_RULO, c, f"{j['name']}.npy"), r8)
            items.append((c, j, r8))
        for (c, j, _), y in zip(items, batch(items)):
            if not np.isfinite(y).all():
                raise SystemExit(f"non-finite {c} {j['name']}")
            sf.write(os.path.join(BOZUK, c, f"{j['name']}.wav"), np.clip(y, -1, 1), 48000, subtype="PCM_16")
    print("done", len(todo))


if __name__ == "__main__":
    main()
