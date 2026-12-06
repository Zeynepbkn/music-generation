"""asama2_besteci §5: the from-scratch condition of the stage-2 listening groups (as asama1 / hibrit_v2_repa sifirdan_uret.py).

The frozen best from-scratch system (transformer_style10_ton_kaydirma best.pt; copy in models/sifirdan_en_iyi_2026-11-19),
style tag only, 30 s, CFG 3 / T 1.0 / top-k 250, flow renderer + Vocos, 22,050 Hz mono, 5-25 s kept; generator and
renderer seed = the group seed 200 + n (ortak2.listening_groups2). The measurement set reuses hibrit_v2_repa/kesitler/olcum/sifirdan.
-> kesitler/dinleme/sifirdan/gNN.wav. Project environment:
    python experiments/iki_asamali_zincir/asama2_besteci/kod/sifirdan_uret.py"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak2 import CUT, EXP2 as EXP, LISTEN_CLIPS2 as LISTEN_CLIPS, ROOT, Log, listening_groups2 as listening_groups  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

SR, SECONDS = 22050, 30.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt")
    p.add_argument("--cikti", help="code test only: write here")
    p.add_argument("--limit", type=int, help="code test only: first N groups")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        styles = yaml.safe_load(f)["styles"]
    jobs = [(g["name"], g["style"], g["seed"]) for g in listening_groups(styles)[:args.limit]]
    out = os.path.join(args.cikti or LISTEN_CLIPS, "sifirdan")
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg, tc = state["config"], state["config"]["train"]
    model = MusicTransformer(cfg["model"], len(cfg["tag_vocab"])).to(device).eval()
    model.load_state_dict(state["model"])
    renderer = TokenRenderer(cfg["renderer_checkpoint"], device)
    vocos = VocosVocoder(device=device)
    temperature = torch.ones(model.levels, 1, device=device)
    new = 0
    for name, style, seed in jobs:
        path = os.path.join(out, f"{name}.wav")
        if os.path.exists(path):
            continue
        tags = tag_ids([f"genre:{style}"], cfg["tag_vocab"], cfg["data"]["max_tags"]).to(device)
        gen = torch.Generator(device=device).manual_seed(seed)
        tokens = generate(model, tags, round(SECONDS * FRAME_RATE), tc["cfg_scale"], temperature, tc["top_k"], gen,
                          SECONDS)
        wav = vocos(renderer.render(tokens[0], "renderer", seed=seed))
        if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
            raise SystemExit(f"sifirdan_uret: {name} silent or non-finite")
        sf.write(path, wav[int(CUT[0] * SR):int(CUT[1] * SR)], SR, subtype="PCM_16")
        new += 1
    log(f"sifirdan_uret: {args.checkpoint} step {state['step']}: {len(jobs)} clips ({new} new) -> "
        f"{os.path.relpath(out, EXP)}")


if __name__ == "__main__":
    main()
