"""LoRA v3, step 3 (v3/on_kayit_v3.md): the single candidate v3 = checkpoint b at scale 0.5 on the 40 ranking prompts.

Seed 2000 + prompt index, like ace_sifir and the v2 candidates in v2/adaylar/. Writes v3/kesitler/v3/<clip>.wav
(5-25 s, model rate, mono). Run with the ACE environment from the project root:
    tools/acestep_env/Scripts/python experiments/hazir_model_pilotu/kod/v3_uret.py"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import (ROOT, V2_RANK_PROMPTS, V2_SEED_BASE, V3_ADAPTER, V3_CLIPS, V3_LORA, V3_SCALE,  # noqa: E402
                   load_prompts, v3_log)
from v2_aday_uret import Generator  # noqa: E402


def main():
    log = v3_log()
    with open(os.path.join(V3_LORA, "erken_durdurma.json"), encoding="utf-8") as f:
        info = json.load(f)
    src = os.path.join(ROOT, info["checkpoint"])
    if not os.path.exists(os.path.join(V3_ADAPTER, "adapter_model.safetensors")):
        os.makedirs(V3_ADAPTER, exist_ok=True)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(os.path.join(src, name), V3_ADAPTER)
    log(f"v3_uret: b = {info['b']} ({info['checkpoint']}) at scale {V3_SCALE}")
    prompts = load_prompts(V2_RANK_PROMPTS)
    out = os.path.join(V3_CLIPS, "v3")
    if all(os.path.exists(os.path.join(out, f"{p['clip']}.wav")) for p in prompts):
        log("v3_uret: already complete")
        return
    gen = Generator(log)
    gen.use(V3_ADAPTER, V3_SCALE)
    gen.run("v3", prompts, V2_SEED_BASE, out)
    log("v3_uret: done")


if __name__ == "__main__":
    main()
