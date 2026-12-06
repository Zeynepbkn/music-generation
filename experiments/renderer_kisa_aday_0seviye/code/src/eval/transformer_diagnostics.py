"""Transformer diagnostics on the validation split: teacher-forced likelihood with own, no and mismatched tags,
then generated tokens against real ones (codebook use, repetition, and a token-histogram style probe), then the melody
of the rendered listening clips (pitch change, tonal clarity, quiet frames; src/eval/audio_measures.py).

Generation results go to sampling/<settings>/ so runs with different CFG, temperature and top-k sit side by side;
each folder's metrics.json records the settings it was made with. `--parts audio` measures clips that already exist."""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.mel_dataset import load_split  # noqa: E402
from src.data.token_dataset import FRAME_RATE, TokenSequences  # noqa: E402
from src.eval.audio_measures import MELODY, measure  # noqa: E402
from src.experiments import checkpoint_path, experiment_dir  # noqa: E402
from src.generate.render import TokenRenderer, mel_to_audio  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402

POSITIONS = ("start", "middle", "end")
KINDS = ("real", "conditional", "unconditional")
CLIP_TAGS = {"real": "gercek_tokenler", "conditional": "uretilen", "unconditional": "etiketsiz"}


def per_window_loss(logits, target, pad):
    """Cross-entropy per window and per (window, level), ignoring the delay padding."""
    ce = F.cross_entropy(logits.float().permute(0, 3, 1, 2), target, ignore_index=pad, reduction="none")
    mask = (target != pad).float()
    return (ce * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)), (ce * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1)


def mismatched_partners(rows, seed):
    """For each track, a track of a different style whose tags stand in as wrong conditioning."""
    rng = np.random.default_rng(seed)
    others = {s: [i for i, r in enumerate(rows) if r["style"] != s] for s in {r["style"] for r in rows}}
    return [int(rng.choice(others[r["style"]])) for r in rows]


@torch.no_grad()
def likelihood(model, val_set, rows, partners, device, pad):
    tracks = []
    for i, row in enumerate(rows):
        seq, tags, seconds = (torch.stack(x) for x in zip(*(val_set[3 * i + k] for k in range(3))))
        wrong = torch.zeros_like(tags)
        partner_tags = val_set.tags[partners[i]][:wrong.shape[1]]
        wrong[:, :len(partner_tags)] = torch.tensor(partner_tags)
        seq, seconds = seq.to(device), seconds.to(device)
        inputs, target = seq[:, :, :-1].repeat(3, 1, 1), seq[:, :, 1:]
        conditions = torch.cat([tags, torch.zeros_like(tags), wrong]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs, conditions, seconds.repeat(3, 1))
        own, none, mismatched = logits.chunk(3)
        loss, levels = per_window_loss(own, target, pad)
        mask = target != pad
        result = {"track_id": row["track_id"], "style": row["style"], "tags": len(val_set.tags[i]),
                  "loss": float(loss.mean()), "uncond_loss": float(per_window_loss(none, target, pad)[0].mean()),
                  "mismatch_loss": float(per_window_loss(mismatched, target, pad)[0].mean()),
                  "accuracy": float(((own.argmax(dim=-1) == target) & mask).sum() / mask.sum()),
                  "top5_accuracy": float(((own.topk(5, dim=-1).indices == target[..., None]).any(-1) & mask).sum()
                                         / mask.sum())}
        result["cond_gain"] = result["uncond_loss"] - result["loss"]
        result["tag_specificity"] = result["mismatch_loss"] - result["loss"]
        result.update({f"level{k}_loss": float(levels[:, k].mean()) for k in range(levels.shape[1])})
        result.update({f"loss_{p}": float(loss[k]) for k, p in enumerate(POSITIONS)})
        tracks.append(result)
        if (i + 1) % 50 == 0:
            print(f"likelihood {i + 1}/{len(rows)}", flush=True)
    return tracks


def histogram(tokens, size):
    return np.bincount(np.asarray(tokens, dtype=np.int64), minlength=size).astype(np.float64)


def js_divergence(p, q):
    p, q = (p + 1e-3) / (p + 1e-3).sum(), (q + 1e-3) / (q + 1e-3).sum()
    m = (p + q) / 2
    return float(0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum())


def style_profiles(rows, token_dir, size):
    """Level-0 code histogram per style over the training split: the reference the style probe compares against."""
    profiles = collections.defaultdict(lambda: np.zeros(size))
    for row in rows:
        profiles[row["style"]] += histogram(np.load(os.path.join(token_dir, f"{row['track_id']}.npy"), mmap_mode="r")[0], size)
    return dict(profiles)


def token_stats(tokens, size, profiles, style):
    """tokens (Q, T) numpy -> codebook use, entropy, repetition and the nearest style profile."""
    row = {}
    for k, level in enumerate(tokens):
        counts = histogram(level, size)
        p = counts[counts > 0] / counts.sum()
        row[f"usage_l{k}"] = float((counts > 0).sum() / size)
        row[f"entropy_l{k}"] = float(-(p * np.log2(p)).sum() / np.log2(size))
    first = tokens[0]
    row["repeat_l0"] = float((first[1:] == first[:-1]).mean())
    grams = [tuple(first[t:t + 4]) for t in range(len(first) - 3)]
    row["ngram4_repeat_l0"] = 1 - len(set(grams)) / len(grams)
    level0 = histogram(first, size)
    divergences = {s: js_divergence(level0, ref) for s, ref in profiles.items()}
    row["style_pred"] = min(divergences, key=divergences.get)
    row["style_correct"] = int(row["style_pred"] == style)
    row["js_own_style"] = divergences[style]
    return row


def pick_tracks(rows, per_style):
    picked = []
    for style in sorted({r["style"] for r in rows}):
        group = [r for r in rows if r["style"] == style]
        picked += group[:: max(1, len(group) // per_style)][:per_style]
    return picked


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(rows, key):
    values = [r[key] for r in rows]
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def sampling_name(sampling):
    return f"cfg{sampling['cfg_scale']:g}_temp{sampling['temperature']:g}_topk{sampling['top_k']}"


def load_transformer(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = MusicTransformer(state["config"]["model"], len(state["config"]["tag_vocab"])).to(device).eval()
    model.load_state_dict(state["model"])
    return model, state


def validation_set(cfg):
    rows = load_split(cfg["data"]["manifest"], "validation")
    mcfg = cfg["model"]
    return rows, TokenSequences(rows, cfg["data"], cfg["tag_vocab"], mcfg["levels"], mcfg["codebook_size"], mcfg["window"],
                                train=False)


def likelihood_diagnostics(model, state, checkpoint, rows, val_set, seed, out_dir, device):
    """Start, middle and end window of every validation track -> tracks.csv and metrics.json in out_dir."""
    tracks = likelihood(model, val_set, rows, mismatched_partners(rows, seed), device, state["config"]["model"]["codebook_size"])
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "tracks.csv"), tracks)
    summary = {"checkpoint": checkpoint, "step": state["step"], "best_val_loss": state["best"], "tracks": len(tracks),
               "seed": seed}
    for key in tracks[0]:
        if key not in ("track_id", "style", "tags"):
            summary[key], summary[f"{key}_std"] = mean_std(tracks, key)
    summary["per_style"] = {s: {k: mean_std([t for t in tracks if t["style"] == s], k)[0]
                                for k in ("loss", "cond_gain", "tag_specificity", "accuracy")}
                            for s in sorted({t["style"] for t in tracks})}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"loss={summary['loss']:.4f} uncond={summary['uncond_loss']:.4f} mismatch={summary['mismatch_loss']:.4f} "
          f"cond_gain={summary['cond_gain']:.4f} tag_specificity={summary['tag_specificity']:.4f} "
          f"accuracy={summary['accuracy']:.3f}", flush=True)
    return summary


def generation_diagnostics(model, renderer, state, checkpoint, rows, val_set, profiles, sampling, opts, out_dir, wav_dir,
                           device, unconditional=True):
    """Own tags with CFG (and optionally no tags without CFG) against same-length crops of the real tracks.

    opts: per_style, gen_seconds, gen_batch, seed, wavs_per_style. Writes generated.csv and metrics.json to out_dir and
    listening files to wav_dir; the real crops are rendered once into the gercek_tokenler folder beside sampling/."""
    cfg, tcfg = state["config"], state["config"]["train"]
    size = cfg["model"]["codebook_size"]
    with open("configs/data.yaml", encoding="utf-8") as f:
        audio = yaml.safe_load(f)["audio"]
    prompts = pick_tracks(rows, opts["per_style"])
    frames = round(opts["gen_seconds"] * FRAME_RATE)
    index = {r["track_id"]: i for i, r in enumerate(rows)}
    tags = torch.stack([val_set[3 * index[r["track_id"]]][1] for r in prompts]).to(device)

    kinds = {"real": []}
    for r in prompts:
        tokens = np.load(os.path.join(cfg["data"]["token_dir"], f"{r['track_id']}.npy"))
        start = max(0, (tokens.shape[1] - frames) // 2)
        kinds["real"].append(torch.from_numpy(tokens[:, start:start + frames].astype(np.int64)))
    runs = [("conditional", tags, sampling["cfg_scale"])]
    if unconditional:
        runs.append(("unconditional", torch.zeros_like(tags), 1))
    for kind, conditions, scale in runs:
        generator = torch.Generator(device=device).manual_seed(opts["seed"])
        kinds[kind] = torch.cat([
            generate(model, conditions[i:i + opts["gen_batch"]], frames, scale, sampling["temperature"], sampling["top_k"],
                     generator, tcfg["sample_total_seconds"]) for i in range(0, len(conditions), opts["gen_batch"])])
        print(f"{sampling_name(sampling)} {kind}: {len(conditions)} x {opts['gen_seconds']:g}s generated", flush=True)

    generated = []
    for kind in (k for k in KINDS if k in kinds):
        for r, tokens in zip(prompts, kinds[kind]):
            generated.append({"kind": kind, "track_id": r["track_id"], "style": r["style"],
                              **token_stats(tokens.cpu().numpy(), size, profiles, r["style"])})
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "generated.csv"), generated)

    real_dir = os.path.join(os.path.dirname(os.path.dirname(wav_dir)), "gercek_tokenler")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(real_dir, exist_ok=True)
    written = collections.Counter()
    for i, r in enumerate(prompts):
        if written[r["style"]] >= opts["wavs_per_style"]:
            continue
        written[r["style"]] += 1
        for kind in KINDS:
            folder = real_dir if kind == "real" else wav_dir
            path = os.path.join(folder, f"{r['style']}_{r['track_id']}_{CLIP_TAGS[kind]}.wav")
            if kind not in kinds or os.path.exists(path):
                continue
            mel = renderer.render(kinds[kind][i].to(device), "renderer", seed=opts["seed"])
            sf.write(path, mel_to_audio(mel, audio, 64), audio["sample_rate"], subtype="PCM_16")

    summary = {"checkpoint": checkpoint, "step": state["step"], "sampling": sampling,
               "total_seconds_condition": tcfg["sample_total_seconds"], "prompts": len(prompts),
               **{k: opts[k] for k in ("per_style", "gen_seconds", "seed")}, "chance_style_accuracy": 1 / len(profiles)}
    for kind in (k for k in KINDS if k in kinds):
        group = [g for g in generated if g["kind"] == kind]
        summary[kind] = {k: mean_std(group, k)[0] for k in group[0] if k not in ("kind", "track_id", "style", "style_pred")}
        g = summary[kind]
        print(f"{sampling_name(sampling)} {kind}: style_acc={g['style_correct']:.2f} usage_l0={g['usage_l0']:.3f} "
              f"entropy_l0={g['entropy_l0']:.3f} repeat_l0={g['repeat_l0']:.3f} "
              f"ngram4_repeat={g['ngram4_repeat_l0']:.3f}", flush=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def audio_diagnostics(out_dir, wav_dir):
    """Melody measures of the listening clips in wav_dir and of the real-token clips of the same tracks.
    Writes audio.csv (one row per clip) and adds an "audio" section (mean and std per kind) to out_dir/metrics.json."""
    real_dir = os.path.join(os.path.dirname(os.path.dirname(wav_dir)), "gercek_tokenler")
    clips = []
    for name in sorted(os.listdir(wav_dir)):
        if not name.endswith(f"_{CLIP_TAGS['conditional']}.wav"):
            continue
        stem = name[:-len(f"_{CLIP_TAGS['conditional']}.wav")]
        style, track_id = stem.split("_", 1)
        for kind in KINDS:
            path = os.path.join(real_dir if kind == "real" else wav_dir, f"{stem}_{CLIP_TAGS[kind]}.wav")
            if not os.path.exists(path):
                continue
            wav, rate = sf.read(path, dtype="float32")
            values = measure(wav, rate)[0]
            clips.append({"kind": kind, "track_id": track_id, "style": style, **{k: values[k] for k in MELODY},
                          "file": os.path.relpath(path).replace("\\", "/")})
    if not clips:
        raise SystemExit(f"no listening clips in {wav_dir}")
    write_csv(os.path.join(out_dir, "audio.csv"), clips)
    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path, encoding="utf-8") as f:
        summary = json.load(f)
    summary["audio"] = {"clips_per_kind": len(clips) // len({c["kind"] for c in clips}), "measures": list(MELODY)}
    for kind in (k for k in KINDS if any(c["kind"] == k for c in clips)):
        group = [c for c in clips if c["kind"] == kind]
        summary["audio"][kind] = {k: mean_std(group, k)[0] for k in MELODY}
        summary["audio"][kind].update({f"{k}_std": mean_std(group, k)[1] for k in MELODY})
        print(f"audio {kind:<13} " + "  ".join(f"{k}={summary['audio'][kind][k]:.3f}" for k in MELODY), flush=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary["audio"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=checkpoint_path("transformer_main"))
    p.add_argument("--parts", nargs="+", choices=["likelihood", "generation", "audio"],
                   default=["likelihood", "generation", "audio"],
                   help="audio measures the clips of the chosen sampling settings, so it also runs on its own")
    p.add_argument("--cfg-scale", type=float, help="default: the checkpoint's training config")
    p.add_argument("--temperature", type=float, help="default: the checkpoint's training config")
    p.add_argument("--top-k", type=int, help="0 turns it off; default: the checkpoint's training config")
    p.add_argument("--no-unconditional", action="store_true", help="skip the no-tag generation baseline")
    p.add_argument("--per-style", type=int, default=4, help="validation tracks per style used as generation prompts")
    p.add_argument("--gen-seconds", type=float, default=30)
    p.add_argument("--gen-batch", type=int, default=10, help="prompts generated together (doubled by CFG)")
    p.add_argument("--wavs-per-style", type=int, default=4,
                   help="clips rendered and measured per style; 1 per style was too noisy to compare models "
                        "(experiments/nota_degisimi_dogrulama_transformer_style10)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", help="default: experiments/<name>/diagnostics")
    p.add_argument("--wav-dir", help="default: the same folder as --out-dir")
    args = p.parse_args()

    torch.set_num_threads(2)
    out_dir = args.out_dir or os.path.join(experiment_dir(args.checkpoint), "diagnostics")
    wav_dir = args.wav_dir or out_dir
    if args.parts == ["audio"]:  # no model needed: the settings come from the checkpoint's config
        cfg = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]
    else:
        device = torch.device("cuda")
        model, state = load_transformer(args.checkpoint, device)
        cfg = state["config"]
        rows, val_set = validation_set(cfg)
    tcfg = cfg["train"]
    sampling = {"cfg_scale": args.cfg_scale if args.cfg_scale is not None else tcfg["cfg_scale"],
                "temperature": args.temperature if args.temperature is not None else tcfg["temperature"],
                "top_k": args.top_k if args.top_k is not None else tcfg["top_k"]}
    name = sampling_name(sampling)

    if "likelihood" in args.parts:
        likelihood_diagnostics(model, state, args.checkpoint, rows, val_set, args.seed, out_dir, device)
    if "generation" in args.parts:
        profiles = style_profiles(load_split(cfg["data"]["manifest"], "train"), cfg["data"]["token_dir"],
                                  cfg["model"]["codebook_size"])
        generation_diagnostics(model, TokenRenderer(cfg["renderer_checkpoint"], device), state, args.checkpoint, rows,
                               val_set, profiles, sampling, vars(args), os.path.join(out_dir, "sampling", name),
                               os.path.join(wav_dir, "sampling", name), device, unconditional=not args.no_unconditional)
    if "audio" in args.parts:
        audio_diagnostics(os.path.join(out_dir, "sampling", name), os.path.join(wav_dir, "sampling", name))


if __name__ == "__main__":
    main()
