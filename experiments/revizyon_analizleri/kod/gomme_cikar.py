"""Per-clip embeddings behind FAD-VGGish, FAD-CLAP and KAD of the main experiment (same models as its olc.py), kept so
that the measures can be tested statistically, and Audiobox PQ of the A3 clips. ACE environment:
    tools/acestep_env/Scripts/python experiments/revizyon_analizleri/kod/gomme_cikar.py --is clap|vggish|pq"""
import argparse
import glob
import json
import os

import librosa
import numpy as np
import torch
from ortak_r import ANA, BOZUK, OLCUM, OUT, ROOT, SYSTEMS

ap = argparse.ArgumentParser()
ap.add_argument("--is", dest="job", required=True)
job = ap.parse_args().job
os.chdir(ROOT)
CLIPS = {s: sorted(glob.glob(f"{ANA}/kesitler/olcum/{s}/*.wav")) for s in SYSTEMS}
os.makedirs(f"{OUT}/gomme", exist_ok=True)


def win(y, r):
    k = int(10 * r)
    return [y[i:i + k] for i in range(0, len(y) - k + 1, k)]


if job == "vggish":
    from frechet_audio_distance import FrechetAudioDistance
    fad = FrechetAudioDistance(model_name="vggish", sample_rate=16000, use_pca=False, use_activation=False, verbose=False)
    from frechet_audio_distance.utils import load_audio_task
    out = {}
    for s, fs in CLIPS.items():
        e = [fad.get_embeddings([load_audio_task(f, 16000, 1, "float32")], sr=16000) for f in fs]
        out[s] = np.stack(e)
        print(s, out[s].shape, flush=True)
    np.savez(f"{OUT}/gomme/vggish.npz", **out)
elif job == "clap":
    import laion_clap
    from huggingface_hub import hf_hub_download
    from transformers import ClapModel, ClapProcessor
    name = "laion/larger_clap_music"
    clap, proc = ClapModel.from_pretrained(name).to("cuda").eval(), ClapProcessor.from_pretrained(name)
    lc = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
    lc.load_ckpt(hf_hub_download("lukewys/laion_clap", "music_audioset_epoch_15_esc_90.14.pt"), verbose=False)
    lc.eval()
    a, b = {}, {}
    for s, fs in CLIPS.items():
        a[s], b[s] = [], []
        for f in fs:
            w = win(librosa.load(f, sr=48000, mono=True)[0], 48000)
            with torch.no_grad():
                x = clap.get_audio_features(**proc(audio=w, sampling_rate=48000, return_tensors="pt").to("cuda"))
                x = torch.nn.functional.normalize(getattr(x, "pooler_output", x), dim=-1).cpu().numpy()
                y = lc.get_audio_embedding_from_data(x=np.stack(w).astype(np.float32), use_tensor=False)
            a[s].append(x)
            b[s].append(y / np.linalg.norm(y, axis=1, keepdims=True))
        a[s], b[s] = np.stack(a[s]), np.stack(b[s])
        print(s, a[s].shape, b[s].shape, flush=True)
    np.savez(f"{OUT}/gomme/clap_kad.npz", **a)
    np.savez(f"{OUT}/gomme/clap_fad.npz", **b)
else:
    from audiobox_aesthetics.infer import initialize_predictor
    aes, res = initialize_predictor(), {}
    fs = sorted(glob.glob(f"{BOZUK}/*/*.wav"))
    for i in range(0, len(fs), 8):
        q = aes.forward([{"path": torch.from_numpy(librosa.load(f, sr=48000, mono=True)[0][None].copy()),
                          "sample_rate": 48000} for f in fs[i:i + 8]])
        for f, x in zip(fs[i:i + 8], q):
            res[os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)[:-4]] = {k: float(v) for k, v in x.items()}
    json.dump(res, open(f"{OLCUM}/a3_audiobox.json", "w"), indent=1)
    print("pq", len(res))
