"""One track with ACE-Step 1.5 turbo (2nd track of the project), optionally with a LoRA adapter; called by app/studio.py.

Same generation setting as experiments/hazir_model_pilotu (8 steps, shift 3, instrumental, no language model).
Writes <out>/ace.wav (stereo, model rate) and <out>/info.json; prints "STAGE <text>" lines for the page's progress.
Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python app/ace_uret.py --caption "jazz, instrumental, piano" --seconds 30 --seed 0 --out <dir>
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACE_DIR = os.path.join(ROOT, "tools", "ACE-Step-1.5")
STEPS, SHIFT = 8, 3.0


def stage(text):
    print(f"STAGE {text}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--caption", required=True)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--adapter", default="", help="LoRA adapter folder (dot-free name); empty = no fine-tuning")
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--model", default="", help="label stored in info.json")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = os.path.abspath(args.out)
    adapter = os.path.abspath(args.adapter) if args.adapter else ""
    os.makedirs(out, exist_ok=True)

    stage("Model yükleniyor")
    started = time.time()
    os.chdir(ACE_DIR)  # ACE-Step finds checkpoints/ from the working directory
    sys.path.insert(0, ACE_DIR)
    import numpy as np
    import soundfile as sf
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    dit = AceStepHandler()
    status, ok = dit.initialize_service(project_root=ACE_DIR, config_path="acestep-v15-turbo", device="cuda")
    if not ok:
        raise SystemExit(f"DiT init failed: {status}")
    if adapter:
        stage("LoRA yükleniyor")
        message = dit.load_lora(adapter)
        if not dit.lora_loaded:
            raise SystemExit(f"LoRA not loaded from {adapter}: {message}")
        dit.set_lora_scale(args.scale)
    load_seconds = time.time() - started

    stage("Besteleniyor")
    t0 = time.time()
    params = GenerationParams(task_type="text2music", caption=args.caption, lyrics="[Instrumental]", instrumental=True,
                              duration=args.seconds, inference_steps=STEPS, shift=SHIFT, seed=args.seed, thinking=False,
                              use_cot_metas=False, use_cot_caption=False, use_cot_language=False,
                              use_constrained_decoding=False)
    config = GenerationConfig(batch_size=1, seeds=[args.seed], use_random_seed=False, audio_format="wav")
    result = generate_music(dit, LLMHandler(), params, config, save_dir=None)
    if not result.success or not result.audios:
        raise SystemExit(f"generation failed: {result.error}")
    audio = result.audios[0]
    wav = audio["tensor"].float().numpy().T
    rate = int(audio["sample_rate"])
    if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
        raise SystemExit("silent or non-finite output")
    sf.write(os.path.join(out, "ace.wav"), wav, rate, subtype="PCM_16")
    with open(os.path.join(out, "info.json"), "w", encoding="utf-8") as f:
        json.dump({"engine": "ace", "model": args.model, "caption": args.caption, "seconds": args.seconds,
                   "seed": args.seed, "adapter": os.path.relpath(adapter, ROOT) if adapter else "",
                   "scale": args.scale if adapter else 0.0, "steps": STEPS, "shift": SHIFT, "sample_rate": rate,
                   "load_seconds": round(load_seconds, 1), "generate_seconds": round(time.time() - t0, 1)},
                  f, indent=2, ensure_ascii=False)
    stage("Tamamlandı")


if __name__ == "__main__":
    main()
