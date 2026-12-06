"""Hybrid pilot, step 6 generation of the from-scratch condition (on_kayit_karar_kurali.md §6).

transformer_style10_ton_kaydirma best.pt, style tag only (genre:<style>), 30 s, the current evaluation setting (CFG 3,
temperature 1.0, top-k 250), flow renderer + Vocos, 22,050 Hz mono, 5-25 s kept; group n -> generator seed n and
renderer seed n, one group per call. Groups from ortak.listening_groups (same as uret.py). Writes
kesitler/dinleme/sifirdan/gNN.wav; finished clips are skipped. Needs olcumler/kontrol.json to allow the listening.
Run from the project root with the project environment:
    python experiments/hibrit_gizil_pilotu/kod/sifirdan_uret.py"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CUT, EXP, LISTEN_CLIPS, MEASURES, ROOT, Log, listening_groups  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

SR, SECONDS = 22050, 30.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt")
    p.add_argument("--cikti", help="code test only: write here, skip the §5 check")
    p.add_argument("--limit", type=int, help="code test only: first N groups")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    if not args.cikti:
        with open(os.path.join(MEASURES, "kontrol.json"), encoding="utf-8") as f:
            check = json.load(f)
        if not check["listening"]:
            raise SystemExit(f"sifirdan_uret: §5 decision is '{check['decision']}', no listening clips")
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        groups = listening_groups(yaml.safe_load(f)["styles"])[:args.limit]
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
    log(f"sifirdan_uret: {args.checkpoint} step {state['step']}, cfg {tc['cfg_scale']} T 1.0 top_k {tc['top_k']}, "
        f"{len(groups)} groups")
    new = 0
    for g in groups:
        path = os.path.join(out, f"{g['name']}.wav")
        if os.path.exists(path):
            continue
        tags = tag_ids([f"genre:{g['style']}"], cfg["tag_vocab"], cfg["data"]["max_tags"]).to(device)
        gen = torch.Generator(device=device).manual_seed(g["seed"])
        tokens = generate(model, tags, round(SECONDS * FRAME_RATE), tc["cfg_scale"], temperature, tc["top_k"], gen,
                          SECONDS)
        wav = vocos(renderer.render(tokens[0], "renderer", seed=g["seed"]))
        if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
            raise SystemExit(f"sifirdan_uret: {g['name']} silent or non-finite")
        sf.write(path, wav[int(CUT[0] * SR):int(CUT[1] * SR)], SR, subtype="PCM_16")
        new += 1
    log(f"sifirdan_uret: {len(groups)} clips ({new} new) -> {os.path.relpath(out, EXP)}")


if __name__ == "__main__":
    main()
