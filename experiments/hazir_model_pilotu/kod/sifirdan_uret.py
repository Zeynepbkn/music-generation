"""Step 3 of the pretrained-model pilot: the from-scratch condition (track 1's best model) on the same 40 prompts.

transformer_style10_ton_kaydirma best.pt, style tag only (genre:<style>), 30 s, the checkpoint's own sampling settings
(CFG 3, temperature 1, top-k 250), torch generator seed 0 per batch of 10 prompts; flow renderer (seed 0) and Vocos,
22,050 Hz mono. Writes kesitler/sifirdan/ham/<clip>.wav (30 s), kesitler/sifirdan/<clip>.wav (5-25 s) and
kesitler/sifirdan/uretim.csv. Run from the project root with the project environment:
    python experiments/hazir_model_pilotu/kod/sifirdan_uret.py"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CLIPS, CUT, GEN_SECONDS, ROOT, Log, load_prompts  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

SR = 22050


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt")
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg, tc = state["config"], state["config"]["train"]
    model = MusicTransformer(cfg["model"], len(cfg["tag_vocab"])).to(device).eval()
    model.load_state_dict(state["model"])
    renderer = TokenRenderer(cfg["renderer_checkpoint"], device)
    vocos = VocosVocoder(device=device)
    frames = round(GEN_SECONDS * FRAME_RATE)
    temperature = torch.ones(model.levels, 1, device=device)
    prompts = load_prompts()
    out = os.path.join(CLIPS, "sifirdan")
    os.makedirs(os.path.join(out, "ham"), exist_ok=True)
    log(f"sifirdan: checkpoint={args.checkpoint} step={state['step']} prompts={len(prompts)} frames={frames} "
        f"cfg={tc['cfg_scale']} T=1.0 top_k={tc['top_k']} seed={args.seed} batch={args.batch}")

    rows = []
    for start in range(0, len(prompts), args.batch):
        part = prompts[start:start + args.batch]
        tags = torch.cat([tag_ids([f"genre:{r['style']}"], cfg["tag_vocab"], cfg["data"]["max_tags"])
                          for r in part]).to(device)
        gen = torch.Generator(device=device).manual_seed(args.seed + start)
        begin = time.perf_counter()
        tokens = generate(model, tags, frames, tc["cfg_scale"], temperature, tc["top_k"], gen, GEN_SECONDS)
        for i, item in enumerate(part):
            wav = vocos(renderer.render(tokens[i], "renderer", seed=0))
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
                raise SystemExit(f"{item['clip']}: silent or non-finite output")
            sf.write(os.path.join(out, "ham", f"{item['clip']}.wav"), wav, SR, subtype="PCM_16")
            sf.write(os.path.join(out, f"{item['clip']}.wav"), wav[int(CUT[0] * SR):int(CUT[1] * SR)], SR,
                     subtype="PCM_16")
            rows.append({"clip": item["clip"], "track_id": item["track_id"], "style": item["style"],
                         "tag": f"genre:{item['style']}", "batch_seed": args.seed + start,
                         "seconds_generated": round(len(wav) / SR, 2), "rate": SR})
        log(f"sifirdan: prompts {start}-{start + len(part) - 1} done in {time.perf_counter() - begin:.0f}s")
    with open(os.path.join(out, "uretim.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"sifirdan: done {len(rows)} clips")


if __name__ == "__main__":
    main()
