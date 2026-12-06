"""hibrit_v2_repa: the from-scratch condition (on_kayit_karar_kurali.md §4, §5).

transformer_style10_ton_kaydirma best.pt, style tag only, 30 s, CFG 3 / T 1.0 / top-k 250 (its evaluation setting),
flow renderer + Vocos, 22,050 Hz mono, 5-25 s kept; generator and renderer seed = the job seed.
--asama olcum -> kesitler/olcum/sifirdan/<style>_<seed>.wav (100); --asama dinleme -> kesitler/dinleme/sifirdan/gNN.wav
(needs olcumler/kontrol.json to allow it). Finished clips are skipped. Project environment:
    python experiments/hibrit_v2_repa/kod/sifirdan_uret.py --asama olcum"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CUT, EXP, LISTEN_CLIPS, MEASURE_CLIPS, MEASURES, ROOT, Log, listening_groups, measure_jobs  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

SR, SECONDS = 22050, 30.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["olcum", "dinleme"], required=True)
    p.add_argument("--checkpoint", default="experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt")
    p.add_argument("--cikti", help="code test only: write here, skip the §4 check")
    p.add_argument("--limit", type=int, help="code test only: first N jobs")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        styles = yaml.safe_load(f)["styles"]
    if args.asama == "olcum":
        jobs, root = measure_jobs(styles)[:args.limit], args.cikti or MEASURE_CLIPS
    else:
        if not args.cikti:
            with open(os.path.join(MEASURES, "kontrol.json"), encoding="utf-8") as f:
                check = json.load(f)
            if not check["listening"]:
                raise SystemExit(f"sifirdan_uret: §4 decision is '{check['decision']}', no listening clips")
        jobs = [(g["name"], g["style"], g["seed"]) for g in listening_groups(styles)[:args.limit]]
        root = args.cikti or LISTEN_CLIPS
    out = os.path.join(root, "sifirdan")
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
