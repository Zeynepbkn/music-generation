"""Generate a full-length track from tags with the Transformer and render it with both systems of the comparison."""
import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.experiments import checkpoint_path, experiment_dir  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder, to_audio  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=checkpoint_path("transformer_main"))
    p.add_argument("--tags", nargs="+", required=True, help="e.g. genre:jazz genre:lofi")
    p.add_argument("--seconds", type=float, default=180)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cfg-scale", type=float)
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--systems", nargs="+", default=["renderer", "decoder"])
    p.add_argument("--vocoder", choices=["vocos", "griffinlim"], default="vocos",
                   help="mel -> audio: trained Vocos (experiments/vocos_main) or Griffin-Lim")
    p.add_argument("--griffin-lim-iters", type=int, default=64)
    p.add_argument("--out-dir", help="default: experiments/<name>/generated")
    args = p.parse_args()

    args.out_dir = args.out_dir or os.path.join(experiment_dir(args.checkpoint), "generated")
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg, tcfg = state["config"], state["config"]["train"]
    vocab = cfg["tag_vocab"]
    unknown = [t for t in args.tags if t not in vocab]
    if unknown:
        raise SystemExit(f"unknown tags {unknown}; known tags: {' '.join(vocab)}")
    model = MusicTransformer(cfg["model"], len(vocab)).to(device).eval()
    model.load_state_dict(state["model"])
    renderer = TokenRenderer(cfg["renderer_checkpoint"], device)
    vocoder = VocosVocoder(device=device) if args.vocoder == "vocos" else None
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]

    sampling = {"cfg_scale": args.cfg_scale if args.cfg_scale is not None else tcfg["cfg_scale"],
                "temperature": args.temperature if args.temperature is not None else tcfg["temperature"],
                "top_k": args.top_k if args.top_k is not None else tcfg["top_k"]}
    frames = round(args.seconds * FRAME_RATE)
    folder = os.path.join(args.out_dir, args.name)
    os.makedirs(folder, exist_ok=True)

    started = time.time()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    tokens = generate(model, tag_ids(args.tags, vocab, cfg["data"]["max_tags"]).to(device), frames,
                      sampling["cfg_scale"], sampling["temperature"], sampling["top_k"], generator, args.seconds,
                      progress=lambda col, total: print(f"  tokens {col}/{total}", flush=True))[0]
    token_seconds = time.time() - started
    np.save(os.path.join(folder, "tokens.npy"), tokens.cpu().numpy().astype(np.uint16))
    print(f"{args.name}: {frames} token frames in {token_seconds:.0f}s", flush=True)

    render_seconds = {}
    for system in args.systems:
        started = time.time()
        wav = to_audio(renderer.render(tokens, system, seed=args.seed), audio, vocoder, args.griffin_lim_iters)
        sf.write(os.path.join(folder, f"{system}.wav"), wav, audio["sample_rate"], subtype="PCM_16")
        render_seconds[system] = round(time.time() - started, 1)
        print(f"{args.name}: {system}.wav in {render_seconds[system]:.0f}s", flush=True)

    with open(os.path.join(folder, "info.json"), "w", encoding="utf-8") as f:
        json.dump({"tags": args.tags, "seconds": args.seconds, "frames": frames, "seed": args.seed, **sampling,
                   "checkpoint": args.checkpoint, "checkpoint_step": state["step"],
                   "vocoder": args.vocoder, "griffin_lim_iters": args.griffin_lim_iters, "token_seconds": round(token_seconds, 1),
                   "render_seconds": render_seconds}, f, indent=2)


if __name__ == "__main__":
    main()
