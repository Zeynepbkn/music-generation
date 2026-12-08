"""acik_ortuk_karsilastirma §4 and §6: clips of the frozen best from-scratch system (the code of
asama2_besteci/kod/sifirdan_uret.py). transformer_style10_ton_kaydirma best.pt (copy in models/sifirdan_en_iyi_2026-11-19),
style tag only, its own frozen setting (CFG, temperature 1.0, top-k from its config), flow renderer + Vocos, 30 s,
5-25 s kept, 22.05 kHz; Transformer and renderer seed = the job seed (dinleme: 300 + n, olcum: 5000 + i).
-> kesitler/<dinleme|olcum>/sifirdan/<name>.wav. Project environment:
    python experiments/acik_ortuk_karsilastirma/kod/sifirdan_uret.py --asama dinleme"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CUT, EXP, LISTEN_CLIPS, MEASURE_CLIPS, ROOT, SIFIRDAN, Log, listening_groups, measure_jobs  # noqa: E402

sys.path.insert(0, ROOT)
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

SR, SECONDS = 22050, 30.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["dinleme", "olcum"], required=True)
    p.add_argument("--cikti", help="code test only: write under this folder")
    p.add_argument("--limit", type=int, help="code test only: first N jobs")
    args = p.parse_args()
    os.chdir(ROOT)
    log = Log()
    with open(os.path.join(EXP, "config.yaml"), encoding="utf-8") as f:
        styles = yaml.safe_load(f)["styles"]
    jobs = listening_groups(styles) if args.asama == "dinleme" else measure_jobs()
    jobs = [(j["name"], j["style"], j["seed"]) for j in jobs][:args.limit]
    root = os.path.join(args.cikti, "kesitler", args.asama) if args.cikti else (LISTEN_CLIPS if args.asama == "dinleme"
                                                                               else MEASURE_CLIPS)
    out = os.path.join(root, "sifirdan")
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda")
    state = torch.load(SIFIRDAN, map_location="cpu", weights_only=False)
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
    log(f"sifirdan_uret: {SIFIRDAN} step {state['step']}: {len(jobs)} clips ({new} new) -> {os.path.relpath(out, EXP)}")


if __name__ == "__main__":
    main()
