"""Long-lived GPU worker for app/studio.py, in the ACE environment: loads a model once and keeps it on the GPU, so only
the first track of an engine waits for loading (before: every track started a new process and reloaded everything).

Engines (same settings as their one-shot scripts and the listenings):
  zincir  composer (asama2 best.pt) -> sesleştirici (asama1 best.pt), as app/zincir_uret.py
  v2b     style-only DiT with MIDI-REPA (acik_ortuk_karsilastirma best.pt), as that experiment's kod/uret.py:
          50 Euler steps, CFG 3.0, 30 s window, kept 5-25 s, 48 kHz mono
  ace     ACE-Step 1.5 turbo, optionally with a LoRA adapter, as app/ace_uret.py
zincir and v2b stay loaded together; ace is large, so loading it unloads the others and the other way round.

Protocol: one JSON request per stdin line, e.g. {"engine": "v2b", "style": "jazz", "seed": 0, "out": "<dir>"}.
Answers on stdout: "STAGE <text>" lines, then "DONE <info json>" or "ERROR <text>". Other lines are library output.
    tools/acestep_env/Scripts/python app/gpu_isci.py"""
import gc
import importlib.util
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACE_DIR = os.path.join(ROOT, "tools", "ACE-Step-1.5")
EXP2 = os.path.join(ROOT, "experiments", "iki_asamali_zincir", "asama2_besteci")
V2B = os.path.join(ROOT, "experiments", "acik_ortuk_karsilastirma")
VAE_DIR = os.path.join(ACE_DIR, "checkpoints", "vae")
VAE_RATE, LATENT_FPS, CUT = 48000, 25, (5.0, 25.0)
ACE_STEPS, ACE_SHIFT = 8, 3.0
sys.path.insert(0, os.path.join(EXP2, "kod"))

loaded = {}  # engine -> its models


def say(kind, text):
    print(f"{kind} {text}", flush=True)


def free(*engines):
    import torch
    for e in engines:
        loaded.pop(e, None)
    gc.collect()
    torch.cuda.empty_cache()


def need(engine):
    """The models of `engine`, loading them (and unloading what does not fit next to them) if needed."""
    if engine in loaded:
        return loaded[engine], 0.0
    say("STAGE", "Model yükleniyor")
    started = time.time()
    free(*[e for e in loaded if (e == "ace") != (engine == "ace")])
    loaded[engine] = {"zincir": load_zincir, "v2b": load_v2b, "ace": load_ace}[engine]()
    return loaded[engine], time.time() - started


def load_zincir():
    import yaml
    from zincir import Besteci, Seslestirici
    with open(os.path.join(EXP2, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {"cfg": cfg, "besteci": Besteci(cfg, os.path.join(EXP2, "checkpoints", "best.pt")), "ses": Seslestirici()}


def load_v2b():
    import torch
    import yaml
    from diffusers import AutoencoderOobleck
    spec = importlib.util.spec_from_file_location("v2b_model", os.path.join(V2B, "kod", "model.py"))
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    with open(os.path.join(V2B, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, "data", "cache", "ace_vae_latents", "istatistik.json"), encoding="utf-8") as f:
        stats = json.load(f)
    state = torch.load(os.path.join(V2B, "checkpoints", "best.pt"), map_location="cuda", weights_only=False)
    model = code.LatentDiT(cfg["model"], len(cfg["styles"]), cfg["data"]["window_frames"]).cuda().eval()
    model.load_state_dict(state["ema"])
    return {"code": code, "cfg": cfg, "model": model, "step": state["step"],
            "vae": AutoencoderOobleck.from_pretrained(VAE_DIR).to("cuda").eval(),
            "mean": torch.tensor(stats["mean"], device="cuda"), "std": torch.tensor(stats["std"], device="cuda")}


def load_ace():
    os.chdir(ACE_DIR)  # ACE-Step finds checkpoints/ from the working directory
    sys.path.insert(0, ACE_DIR)
    from acestep.handler import AceStepHandler
    dit = AceStepHandler()
    status, ok = dit.initialize_service(project_root=ACE_DIR, config_path="acestep-v15-turbo", device="cuda")
    os.chdir(ROOT)
    if not ok:
        raise RuntimeError(f"DiT init failed: {status}")
    return {"dit": dit, "adapter": ""}


def run_zincir(req):
    import numpy as np
    import soundfile as sf
    import torch
    m, load_s = need("zincir")
    if req["style"] not in m["cfg"]["styles"]:
        raise RuntimeError(f"unknown style {req['style']}")
    say("STAGE", "Notalar besteleniyor")
    t0 = time.time()
    roll = m["besteci"].compose(req["style"], req["seed"])
    if not torch.isfinite(roll).all():
        raise RuntimeError("composer roll non-finite")
    roll = np.round(roll.cpu().numpy() * 255).astype(np.uint8)  # as uret.py: saved as uint8, rendered from that
    np.save(os.path.join(req["out"], "rulo.npy"), roll)
    say("STAGE", "Seslendiriliyor")
    wav = m["ses"].render(req["style"], torch.from_numpy(roll.astype(np.float32) / 255.0), req["seed"])
    check(wav)
    sf.write(os.path.join(req["out"], "zincir.wav"), np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
    s = m["cfg"]["sample"]
    return {"engine": "zincir", "style": req["style"], "seed": req["seed"], "seconds": len(wav) / VAE_RATE,
            "besteci_step": m["besteci"].step, "seslestirici_step": m["ses"].step, "besteci_steps": s["steps"],
            "besteci_cfg": s["cfg_scale"], "load_seconds": round(load_s, 1), "generate_seconds": round(time.time() - t0, 1)}


def run_v2b(req):
    import numpy as np
    import soundfile as sf
    import torch
    m, load_s = need("v2b")
    cfg = m["cfg"]
    if req["style"] not in cfg["styles"]:
        raise RuntimeError(f"unknown style {req['style']}")
    say("STAGE", "Besteleniyor")
    t0 = time.time()
    s = cfg["sample"]
    g = torch.Generator(device="cuda").manual_seed(req["seed"])
    z = m["code"].sample(m["model"], torch.tensor([cfg["styles"].index(req["style"])], device="cuda"),
                         round(s["seconds"] * LATENT_FPS), cfg["model"]["latent_channels"], s["steps"], s["cfg_scale"],
                         g)[0]
    say("STAGE", "Sese çevriliyor")
    with torch.no_grad():
        wav = m["vae"].decode((z * m["std"] + m["mean"]).T[None].float()).sample[0].float().cpu().numpy().mean(axis=0)
    wav = wav[int(CUT[0] * VAE_RATE):int(CUT[1] * VAE_RATE)]
    check(wav)
    sf.write(os.path.join(req["out"], "v2b.wav"), np.clip(wav, -1, 1), VAE_RATE, subtype="PCM_16")
    return {"engine": "v2b", "style": req["style"], "seed": req["seed"], "seconds": len(wav) / VAE_RATE,
            "model_step": m["step"], "steps": s["steps"], "cfg_scale": s["cfg_scale"],
            "load_seconds": round(load_s, 1), "generate_seconds": round(time.time() - t0, 1)}


def run_ace(req):
    import numpy as np
    import soundfile as sf
    m, load_s = need("ace")
    dit, adapter = m["dit"], os.path.abspath(req["adapter"]) if req.get("adapter") else ""
    if adapter and adapter != m["adapter"]:
        say("STAGE", "LoRA yükleniyor")
        if m["adapter"]:
            dit.unload_lora()
            m["adapter"] = ""
        message = dit.load_lora(adapter)
        if not dit.lora_loaded:
            raise RuntimeError(f"LoRA not loaded from {adapter}: {message}")
        m["adapter"] = adapter
    if dit.lora_loaded:
        # unload_lora() leaves the LoRA layers in the decoder (its restore hits missing keys), so the
        # untuned model is reached by switching the adapter layers off, not by unloading them.
        dit.set_use_lora(bool(adapter))
    if adapter:
        dit.set_lora_scale(req["scale"])
    say("STAGE", "Besteleniyor")
    t0 = time.time()
    os.chdir(ACE_DIR)
    try:
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.llm_inference import LLMHandler
        params = GenerationParams(task_type="text2music", caption=req["caption"], lyrics="[Instrumental]",
                                  instrumental=True, duration=req["seconds"], inference_steps=ACE_STEPS, shift=ACE_SHIFT,
                                  seed=req["seed"], thinking=False, use_cot_metas=False, use_cot_caption=False,
                                  use_cot_language=False, use_constrained_decoding=False)
        config = GenerationConfig(batch_size=1, seeds=[req["seed"]], use_random_seed=False, audio_format="wav")
        result = generate_music(dit, LLMHandler(), params, config, save_dir=None)
    finally:
        os.chdir(ROOT)
    if not result.success or not result.audios:
        raise RuntimeError(f"generation failed: {result.error}")
    audio = result.audios[0]
    wav, rate = audio["tensor"].float().numpy().T, int(audio["sample_rate"])
    check(wav, 1e-4)
    sf.write(os.path.join(req["out"], "ace.wav"), wav, rate, subtype="PCM_16")
    return {"engine": "ace", "model": req.get("model", ""), "caption": req["caption"], "seconds": req["seconds"],
            "seed": req["seed"], "adapter": os.path.relpath(adapter, ROOT) if adapter else "",
            "scale": req["scale"] if adapter else 0.0, "steps": ACE_STEPS, "shift": ACE_SHIFT, "sample_rate": rate,
            "load_seconds": round(load_s, 1), "generate_seconds": round(time.time() - t0, 1)}


def check(wav, floor=1e-3):
    import numpy as np
    if not np.isfinite(wav).all() or np.abs(wav).max() < floor:
        raise RuntimeError("silent or non-finite output")


def main():
    os.chdir(ROOT)
    say("READY", "gpu_isci")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            req["out"] = os.path.abspath(req["out"])
            os.makedirs(req["out"], exist_ok=True)
            info = {"zincir": run_zincir, "v2b": run_v2b, "ace": run_ace}[req["engine"]](req)
            with open(os.path.join(req["out"], "info.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2, ensure_ascii=False)
            say("STAGE", "Tamamlandı")
            say("DONE", json.dumps(info, ensure_ascii=False))
        except Exception as error:  # noqa: BLE001  the worker stays up for the next request
            traceback.print_exc(file=sys.stdout)
            if "out of memory" in str(error).lower():
                free(*list(loaded))
            say("ERROR", " ".join(str(error).split()) or type(error).__name__)


if __name__ == "__main__":
    main()
