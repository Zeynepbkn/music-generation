"""LoRA v2, steps 3 and 6 (v2/on_kayit_v2.md): generate the candidates.

--asama siralama: ace_sifir and every candidate (checkpoint x scale) on the 40 ranking prompts, seed 2000 + index.
    Checkpoints = {r(b/4), r(b/2), b, b+5, b+10} from v2/lora/erken_durdurma.json (r = nearest multiple of 5, >= 5),
    only saved ones; scales 0.25 / 0.5 / 0.75 / 1.0. Writes v2/adaylar/<name>/<clip>.wav and v2/adaylar/adaylar.json.
--asama son: the candidates chosen in v2/olcumler/siralama.json on the never-listened pilot prompts (*_03, *_04),
    seed 1000 + index like the pilot's ace_sifir clips, into kesitler/v2_<name>/.
Clips are the 5-25 s window, model rate, mono. Candidate names: ep<epoch>_g<scale x 100>, e.g. ep020_g050.
Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/v2_aday_uret.py --asama siralama"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import (ACE_DIR, CLIPS, CUT, GEN_SECONDS, SEED_BASE, V2_ADAPTERS, V2_CANDIDATES, V2_LORA,  # noqa: E402
                   V2_MEASURES, V2_RANK_PROMPTS, V2_SCALES, V2_SEED_BASE, load_prompts, v2_log)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

STEPS, SHIFT = 8, 3.0


def r5(x):
    return max(5, int(5 * round(x / 5)))


def candidate_epochs():
    with open(os.path.join(V2_LORA, "erken_durdurma.json"), encoding="utf-8") as f:
        info = json.load(f)
    b = info["b"]
    saved = {row["epoch"] for row in info["curve"] if row["checkpoint"]}
    wanted = [r5(b / 4), r5(b / 2), b, b + 5, b + 10]
    return b, sorted({e for e in wanted if e in saved})


def adapter_dir(epoch):
    """Dot-free copy (ACE-Step names the adapter after its folder and rejects dots)."""
    target = os.path.join(V2_ADAPTERS, f"ep{epoch:03d}")
    if not os.path.exists(os.path.join(target, "adapter_model.safetensors")):
        src = glob.glob(os.path.join(V2_LORA, "checkpoints", f"epoch_{epoch}_loss_*"))
        if len(src) != 1:
            raise SystemExit(f"checkpoint of epoch {epoch}: found {src}")
        os.makedirs(target, exist_ok=True)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(os.path.join(src[0], name), target)
    return target


class Generator:
    def __init__(self, log):
        os.chdir(ACE_DIR)  # ACE-Step finds checkpoints/ from the working directory
        sys.path.insert(0, ACE_DIR)
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.llm_inference import LLMHandler
        self.GenerationConfig, self.GenerationParams, self.generate_music = GenerationConfig, GenerationParams, generate_music
        self.dit = AceStepHandler()
        status, ok = self.dit.initialize_service(project_root=ACE_DIR, config_path="acestep-v15-turbo", device="cuda")
        if not ok:
            raise SystemExit(f"DiT init failed: {status}")
        self.llm = LLMHandler()  # never initialised: thinking and CoT are off
        self.log = log

    def use(self, adapter, scale):
        if self.dit.lora_loaded:
            message = self.dit.unload_lora()
            if not message.startswith("✅"):
                raise SystemExit(f"unload failed: {message}")
        if adapter is None:
            return
        message = self.dit.load_lora(adapter)
        if not message.startswith("✅") or not self.dit.lora_loaded:
            raise SystemExit(f"LoRA not loaded from {adapter}: {message}")
        message = self.dit.set_lora_scale(scale)
        if not message.startswith("✅"):
            raise SystemExit(f"scale {scale} not set: {message}")
        self.log(f"v2_aday_uret: {message} ({adapter})")

    def run(self, name, prompts, seed_base, out):
        os.makedirs(out, exist_ok=True)
        rows = []
        for item in prompts:
            path = os.path.join(out, f"{item['clip']}.wav")
            seed = seed_base + item["index"]
            if os.path.exists(path):
                continue
            params = self.GenerationParams(task_type="text2music", caption=item["caption"], lyrics="[Instrumental]",
                                           instrumental=True, duration=GEN_SECONDS, inference_steps=STEPS, shift=SHIFT,
                                           seed=seed, thinking=False, use_cot_metas=False, use_cot_caption=False,
                                           use_cot_language=False, use_constrained_decoding=False)
            config = self.GenerationConfig(batch_size=1, seeds=[seed], use_random_seed=False, audio_format="wav")
            start = time.perf_counter()
            result = self.generate_music(self.dit, self.llm, params, config, save_dir=None)
            if not result.success or not result.audios:
                raise SystemExit(f"{name}/{item['clip']}: generation failed: {result.error}")
            audio = result.audios[0]
            wav = audio["tensor"].float().numpy().T.mean(axis=1)
            rate = int(audio["sample_rate"])
            if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
                raise SystemExit(f"{name}/{item['clip']}: silent or non-finite output")
            sf.write(path, wav[int(CUT[0] * rate):int(CUT[1] * rate)], rate, subtype="PCM_16")
            rows.append({"candidate": name, "clip": item["clip"], "seed": seed,
                         "wall_s": round(time.perf_counter() - start, 2)})
        if rows:
            with open(os.path.join(out, "uretim.csv"), "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, list(rows[0]))
                if f.tell() == 0:
                    w.writeheader()
                w.writerows(rows)
        self.log(f"v2_aday_uret: {name} {len(prompts)} clips ({len(rows)} new) -> {os.path.relpath(out, os.path.dirname(V2_CANDIDATES))}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asama", choices=["siralama", "son"], required=True)
    args = p.parse_args()
    log = v2_log()

    if args.asama == "siralama":
        b, epochs = candidate_epochs()
        candidates = [{"name": "ace_sifir", "epoch": 0, "scale": 0.0}]
        candidates += [{"name": f"ep{e:03d}_g{int(s * 100):03d}", "epoch": e, "scale": s}
                       for e in epochs for s in V2_SCALES]
        log(f"v2_aday_uret: b = {b}, checkpoints {epochs} x scales {list(V2_SCALES)} = {len(candidates) - 1} candidates")
        os.makedirs(V2_CANDIDATES, exist_ok=True)
        with open(os.path.join(V2_CANDIDATES, "adaylar.json"), "w", encoding="utf-8") as f:
            json.dump({"b": b, "epochs": epochs, "candidates": candidates}, f, indent=2)
        prompts = load_prompts(V2_RANK_PROMPTS)
        jobs = [(c, os.path.join(V2_CANDIDATES, c["name"])) for c in candidates]
        seed_base = V2_SEED_BASE
    else:
        with open(os.path.join(V2_MEASURES, "siralama.json"), encoding="utf-8") as f:
            chosen = json.load(f)["chosen"]
        if not chosen:
            raise SystemExit("no candidate chosen; no final listening (see v2/olcumler/siralama.json)")
        prompts = [p for p in load_prompts() if not p["listening"]]  # *_03, *_04
        jobs = [(c, os.path.join(CLIPS, f"v2_{c['name']}")) for c in chosen]
        seed_base = SEED_BASE

    gen = None  # the model is loaded once, adapters are swapped
    for c, out in sorted(jobs, key=lambda job: (job[0]["epoch"], job[0]["scale"])):
        if all(os.path.exists(os.path.join(out, f"{it['clip']}.wav")) for it in prompts):
            log(f"v2_aday_uret: {c['name']} already complete")
            continue
        gen = gen or Generator(log)
        gen.use(adapter_dir(c["epoch"]) if c["epoch"] else None, c["scale"])
        gen.run(c["name"], prompts, seed_base, out)
    log(f"v2_aday_uret: {args.asama} done")


if __name__ == "__main__":
    main()
