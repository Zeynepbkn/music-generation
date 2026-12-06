"""Generate the ACE-Step 1.5 conditions of the pilot: ace_sifir (no fine-tuning) and ace_lora (with our LoRA).

Run with the separate environment, from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/acestep_uret.py --kosul ace_sifir
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/acestep_uret.py --kosul ace_lora --lora <adapter dir>
    ... --kosul ace_sifir --limit 1 --cikti duman_testi       (step 0 smoke test, never listened to for the decision)

Turbo DiT only (no 5 Hz LM, no "thinking"): caption from istemler.json, lyrics [Instrumental], 30 s, turbo defaults
(8 steps, shift 3), seed = 1000 + prompt index. Writes kesitler/<kosul>/ham/<clip>.wav (30 s, model rate, stereo) and
kesitler/<kosul>/<clip>.wav (the 5-25 s window), plus kesitler/<kosul>/uretim.csv (settings, time, peak VRAM)."""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import ACE_DIR, CLIPS, CUT, EXP, GEN_SECONDS, SEED_BASE, Log, load_prompts  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

STEPS, SHIFT = 8, 3.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kosul", choices=["ace_sifir", "ace_lora"], required=True)
    p.add_argument("--lora", help="adapter folder (required for ace_lora)")
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--limit", type=int, help="only the first N prompts (smoke test)")
    p.add_argument("--cikti", help="folder name under kesitler/ (default: --kosul)")
    p.add_argument("--klipler", nargs="+", help="only these clip names (diagnostic test)")
    args = p.parse_args()
    if args.kosul == "ace_lora" and not args.lora:
        p.error("--lora is required for ace_lora")
    lora = os.path.abspath(args.lora) if args.lora else None

    log = Log()
    prompts = load_prompts()[:args.limit]
    if args.klipler:
        prompts = [item for item in prompts if item["clip"] in args.klipler]
        if len(prompts) != len(args.klipler):
            raise SystemExit(f"unknown clip names in {args.klipler}")
    out = os.path.join(CLIPS, args.cikti or args.kosul)
    os.makedirs(os.path.join(out, "ham"), exist_ok=True)

    os.chdir(ACE_DIR)  # ACE-Step finds checkpoints/ from the working directory
    sys.path.insert(0, ACE_DIR)
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    dit = AceStepHandler()
    status, ok = dit.initialize_service(project_root=ACE_DIR, config_path="acestep-v15-turbo", device="cuda")
    if not ok:
        raise SystemExit(f"DiT init failed: {status}")
    if lora:
        # load_lora only returns a message on failure and the base model would silently stand in for the LoRA
        message = dit.load_lora(lora)
        log(f"{args.kosul}: {message}")
        if not message.startswith("✅") or not getattr(dit, "lora_loaded", False):
            raise SystemExit(f"LoRA not loaded from {lora}: {message}")
        log(f"{args.kosul}: {dit.set_lora_scale(args.lora_scale)}")
    llm = LLMHandler()  # not initialised: thinking and CoT are off, the LM is never called
    log(f"{args.kosul}: start prompts={len(prompts)} out={os.path.relpath(out, EXP)} steps={STEPS} shift={SHIFT} "
        f"seconds={GEN_SECONDS} lora={lora} scale={args.lora_scale if lora else None}")

    rows = []
    for item in prompts:
        seed = SEED_BASE + item["index"]
        params = GenerationParams(task_type="text2music", caption=item["caption"], lyrics="[Instrumental]",
                                  instrumental=True, duration=GEN_SECONDS, inference_steps=STEPS, shift=SHIFT,
                                  seed=seed, thinking=False, use_cot_metas=False, use_cot_caption=False,
                                  use_cot_language=False, use_constrained_decoding=False)
        config = GenerationConfig(batch_size=1, seeds=[seed], use_random_seed=False, audio_format="wav")
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = generate_music(dit, llm, params, config, save_dir=None)
        seconds = time.perf_counter() - start
        if not result.success or not result.audios:
            raise SystemExit(f"{item['clip']}: generation failed: {result.error}")
        audio = result.audios[0]
        wav = audio["tensor"].float().numpy().T  # (samples, channels)
        rate = int(audio["sample_rate"])
        if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
            raise SystemExit(f"{item['clip']}: silent or non-finite output")
        sf.write(os.path.join(out, "ham", f"{item['clip']}.wav"), wav, rate, subtype="PCM_16")
        sf.write(os.path.join(out, f"{item['clip']}.wav"), wav[int(CUT[0] * rate):int(CUT[1] * rate)], rate,
                 subtype="PCM_16")
        row = {"clip": item["clip"], "track_id": item["track_id"], "style": item["style"], "caption": item["caption"],
               "seed": seed, "steps": STEPS, "shift": SHIFT, "guidance_scale": params.guidance_scale,
               "seconds_generated": round(wav.shape[0] / rate, 2), "rate": rate, "wall_s": round(seconds, 2),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "lora": lora or "",
               "lora_scale": args.lora_scale if lora else ""}
        rows.append(row)
        log(f"{args.kosul}: {item['clip']} seed={seed} {row['wall_s']}s vram={row['peak_vram_gb']}GB")
    with open(os.path.join(out, "uretim.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"{args.kosul}: done {len(rows)} clips, mean {np.mean([r['wall_s'] for r in rows]):.1f}s per clip")


if __name__ == "__main__":
    main()
