"""Holographic Streamlit studio: generate tracks from tags with the Transformer and render them with both systems.

Run from the project root:  streamlit run app/studio.py
"""
import base64
import glob
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # checkpoints store paths relative to the project root
os.makedirs(os.path.join(ROOT, "data", "cache", "numba"), exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(ROOT, "data", "cache", "numba"))

import librosa  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.data.token_dataset import FRAME_RATE  # noqa: E402
from src.experiments import experiment_dir, resolve_checkpoint  # noqa: E402
from src.generate.render import TokenRenderer, VocosVocoder, to_audio  # noqa: E402
from src.models.transformer import MusicTransformer, generate  # noqa: E402
from src.train.train_transformer import tag_ids  # noqa: E402

APP_DIR = os.path.join(ROOT, "app")
PREFERRED_CHECKPOINT = "experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt"
STYLE_LABELS = {
    "ambient": "Ambient", "chillout": "Chillout", "classical": "Klasik",
    "easylistening": "Hafif müzik", "electronic": "Elektronik", "jazz": "Caz",
    "lofi": "Lo-fi", "newage": "New age", "other": "Diğer", "soundtrack": "Film müziği",
}
SYSTEMS = {"renderer": "Flow renderer", "decoder": "VQ-VAE dekoder", "ace": "ACE-Step", "zincir": "Kaskad",
           "v2b": "Hizalanmış model"}
ENGINES = {"scratch": "Sıfırdan model (Transformer)", "ace": "Hazır model (ACE-Step 1.5)",
           "v2b": "Sembolik temsil hizalama (MIDI-REPA)", "zincir": "Kaskad: besteci → sentezleyici"}
# 2nd track (experiments/hazir_model_pilotu): ACE-Step runs in its own environment, called as a subprocess.
ACE_PYTHON = os.path.join(ROOT, "tools", "acestep_env", "Scripts", "python.exe")
ACE_OUT = "experiments/hazir_model_pilotu/generated"
ACE_MODELS = {  # key: (label, adapter folder or "", LoRA scale); the first available one is the default
    "lora_v2": ("LoRA v2 · yarım güç (önerilen)", "experiments/hazir_model_pilotu/v2/aday_adaptorler/ep100", 0.5),
    "lora_v3": ("LoRA v3 · tam veri · yarım güç (v2'den farksız)", "experiments/hazir_model_pilotu/v3/adaptor", 0.5),
    "ace_sifir": ("İnce ayarsız ACE-Step", "", 0.0),
}
# Two-stage chain (experiments/iki_asamali_zincir): composer -> sesleştirici, also in the ACE environment.
ZINCIR_OUT = "experiments/iki_asamali_zincir/generated"
# Implicit alignment (experiments/acik_ortuk_karsilastirma): style-only DiT trained with MIDI-REPA, also ACE environment.
V2B_OUT = "experiments/acik_ortuk_karsilastirma/generated"
ACE_STYLE_TEXT = {"ambient": "ambient", "chillout": "chillout", "classical": "classical",  # as in the LoRA captions
                  "easylistening": "easy listening", "electronic": "electronic", "jazz": "jazz",
                  "lofi": "lofi hip hop", "newage": "new age", "other": "instrumental", "soundtrack": "soundtrack"}
GROUPS = {"genre": ("Tür", "🎷"), "instrument": ("Enstrüman", "🎹"), "mood": ("Ruh hali", "🌙")}
PRESETS = {
    "☕ Caz Lofi": ["genre:jazz", "genre:lofi"],
    "🌌 Uzay Ambient": ["genre:ambient", "mood:space", "instrument:pad"],
    "🎬 Sinematik": ["genre:orchestral", "instrument:orchestra", "mood:film"],
    "🌴 Bossa Yaz": ["genre:bossanova", "instrument:acousticguitar", "mood:summer"],
    "🎹 Hüzünlü Piyano": ["instrument:piano", "mood:sad", "mood:melancholic"],
    "🌆 Synthwave": ["genre:synthpop", "genre:80s", "instrument:synthesizer", "mood:retro"],
    "🧘 Sakin Gitar": ["instrument:guitar", "mood:relaxing"],
    "🌊 Elektronik Sakin": ["instrument:piano", "genre:electronic", "mood:calm"],
}
# Single-hue sequential ramp for spectrogram magnitude: pale mint -> deep forest green.
HOLO_CMAP = LinearSegmentedColormap.from_list("holo", ["#f4faf0", "#d3ebcb", "#9dd3a5", "#4f9f78", "#1f5c47"])

st.set_page_config(page_title="Müzik Bahçesi", page_icon="🎼", layout="wide")


# ---------- data ----------

def checkpoints():
    found = glob.glob("experiments/transformer*/checkpoints/best.pt") + glob.glob("experiments/transformer*/checkpoints/last.pt")
    return sorted((p.replace("\\", "/") for p in found), key=lambda p: (p != PREFERRED_CHECKPOINT, p))


def checkpoint_label(path):
    if path == PREFERRED_CHECKPOINT:
        return "Ton kaydırmalı model · loss 4,7916 · en iyi kayıt"
    return path.split("/")[1] + " · " + os.path.basename(path)[:-3]


@st.cache_data
def run_config(checkpoint):
    with open(os.path.join(experiment_dir(checkpoint), "config_resolved.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data
def audio_config():
    with open("configs/data.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["audio"]


VOCODERS = {"vocos": "Vocos (önerilen)", "griffinlim": "Griffin-Lim"}


@st.cache_resource(show_spinner=False)
def load_vocoder():
    return VocosVocoder()


@st.cache_resource(show_spinner=False, max_entries=1)
def load_models(checkpoint):
    device = torch.device("cuda")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = MusicTransformer(cfg["model"], len(cfg["tag_vocab"])).to(device).eval()
    model.load_state_dict(state["model"])
    return model, TokenRenderer(cfg["renderer_checkpoint"], device), cfg, state["step"]


def min_seconds(cfg):
    renderer_cfg = run_config(resolve_checkpoint(cfg["renderer_checkpoint"]))["data"]
    return renderer_cfg["segment_frames"] // renderer_cfg["token_stride"] / FRAME_RATE


def out_dir(checkpoint):
    """Tracks are kept with the experiment whose checkpoint made them."""
    return os.path.join(experiment_dir(checkpoint), "generated").replace("\\", "/")


def generated_tracks(folder):
    folders = [os.path.dirname(p) for p in glob.glob(os.path.join(folder, "*", "info.json"))]
    return sorted(folders, key=os.path.getmtime, reverse=True)


# ---------- visuals ----------

def html(markup):
    st.html(markup)


def inject_theme():
    with open(os.path.join(APP_DIR, "holo.css"), encoding="utf-8") as f:
        html(f"<style>{f.read()}</style>")
    import math
    rng = random.Random(11)
    greens = ["#3f8a64", "#58a577", "#7bbd82", "#98bd55", "#4e9f8c", "#6fae8a"]
    vines = []
    W, H = 70, 400  # drawing box of one vine (the stem is drawn in it, the notes hang from points of the curve)
    for i in range(13):  # curly vines hanging from the top edge, evenly spread over the width
        length = rng.uniform(26, 58)  # vh
        amp, turns, phase = rng.uniform(13, 24), rng.uniform(1.3, 2.6), rng.uniform(0, 6.28)
        point = lambda y: (W / 2 + amp * math.sin(turns * 2 * math.pi * y / H + phase) * (0.45 + 0.55 * y / H), y)
        stem = " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(H * k / 60) for k in range(61)))
        count = int(length / 4.2)
        leaves = []
        for k in range(count):
            y = H * (k + rng.uniform(0.15, 0.85)) / count
            x, _ = point(y)
            side = rng.choice((-1, 1))
            leaves.append(
                f'<span class="n" style="left:{x / W * 100:.1f}%;top:{y / H * 100:.1f}%;--off:{side * rng.uniform(3, 9):.0f}px;'
                f'font-size:{rng.uniform(18, 33):.0f}px;--c:{rng.choice(greens)};--alpha:{rng.uniform(0.7, 0.95):.2f};'
                f'--r0:{side * rng.uniform(5, 35):.0f}deg;--fd:{rng.uniform(2.6, 5.2):.1f}s;'
                f'--fdelay:-{rng.uniform(0, 5):.1f}s">{rng.choice("♪♫♬♩♭♯")}</span>')
        vines.append(
            f'<div class="vine" style="left:{1 + i * 7.7 + rng.uniform(-1.5, 1.5):.1f}%;height:{length:.0f}vh;'
            f'--amp:{rng.uniform(2.2, 4.8):.1f}deg;--sd:{rng.uniform(6.5, 11.5):.1f}s;--sdelay:-{rng.uniform(0, 10):.1f}s">'
            f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none"><polyline points="{stem}" fill="none" '
            f'stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>{"".join(leaves)}</div>')
    html(f'<div class="holo-bg"><div class="aurora a1"></div><div class="aurora a2"></div><div class="aurora a3"></div>'
         f'{"".join(vines)}</div>')


def hero():
    html("""<div class="hero"><div class="eyebrow">Transformer · RVQ token · Flow Matching</div>
        <h1>Müzik Bahçesi</h1>
        <p>Tür, enstrüman ve ruh hali seç; model sıfırdan yeni bir parça bestelesin, renderer sese dönüştürsün.</p>
        </div>""")


def card_title(glyph, text):
    html(f'<div class="card-title"><span class="glyph">{glyph}</span>{text}</div>')


def ready_banner():
    html('<div style="text-align:center;padding:1.2rem 1rem;margin:.6rem 0;border-radius:16px;'
         'border:1px solid rgba(79,159,120,.5);background:rgba(124,188,132,.22)">'
         '<div style="font-size:3.2rem;line-height:1">🎧</div>'
         '<div style="font-size:1.25rem;font-weight:600;margin-top:.4rem">Müzik dinlemeye hazır</div>'
         '<div style="opacity:.75;font-size:.9rem">Parça aşağıda; oynat tuşuna basman yeterli.</div></div>')


def chips(tags):
    if not tags:
        return '<div class="chips"><span class="chip free">✦ serbest (etiketsiz)</span></div>'
    return '<div class="chips">' + "".join(
        f'<span class="chip {t.split(":")[0]}">{t.split(":")[1]}</span>' for t in tags) + "</div>"


def stats(items):
    return '<div class="stats">' + "".join(
        f'<div class="stat"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in items) + "</div>"


def equalizer(text):
    bars = "".join(f'<span style="animation-delay:{-i * 0.13 % 1:.2f}s,{-i * 0.1:.1f}s"></span>' for i in range(28))
    return f'<div class="eq-wrap"><div class="eq">{bars}</div><div class="eq-text">{text}</div></div>'


@st.cache_data(show_spinner=False)
def encoded_audio(path, mtime):
    """OGG keeps the embedded player light; fall back to WAV if libsndfile cannot write Vorbis.

    Written in blocks: libsndfile's Vorbis encoder overflows the stack on one large write.
    """
    wav, sr = sf.read(path, dtype="float32")
    buf = io.BytesIO()
    try:
        with sf.SoundFile(buf, "w", sr, 1 if wav.ndim == 1 else wav.shape[1], format="OGG", subtype="VORBIS",
                          compression_level=0.0) as f:
            for i in range(0, len(wav), 4096):
                f.write(wav[i:i + 4096])
        mime = "audio/ogg"
    except (RuntimeError, sf.LibsndfileError):
        buf = io.BytesIO(open(path, "rb").read())
        mime = "audio/wav"
    return base64.b64encode(buf.getvalue()).decode(), mime


def holo_player(path, title, height=380):
    data, mime = encoded_audio(path, os.path.getmtime(path))
    with open(os.path.join(APP_DIR, "visualizer.html"), encoding="utf-8") as f:
        page = f.read()
    components.html(page.replace("__TITLE__", title).replace("__MIME__", mime).replace("__SRC__", data), height=height)


@st.cache_data(show_spinner=False)
def spectrogram_png(path, mtime):
    audio = audio_config()
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:  # ACE-Step writes stereo
        wav = wav.mean(axis=1)
    mel = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=audio["n_fft"], hop_length=audio["hop_length"],
                                         n_mels=audio["n_mels"], fmax=audio["fmax"])
    db = librosa.power_to_db(mel, ref=np.max, top_db=80)
    fig, ax = plt.subplots(figsize=(12, 2.4), dpi=110)
    ax.imshow(db, origin="lower", aspect="auto", cmap=HOLO_CMAP, interpolation="bilinear")
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    return buf.getvalue()


def track_view(folder, key):
    with open(os.path.join(folder, "info.json"), encoding="utf-8") as f:
        info = json.load(f)
    available = [s for s in SYSTEMS if os.path.exists(os.path.join(folder, f"{s}.wav"))]
    if not available:
        st.warning("Bu klasörde henüz ses dosyası yok.")
        return
    if info.get("engine") == "ace":
        html('<div class="chips">' + "".join(f'<span class="chip genre">{t.strip()}</span>'
                                             for t in info["caption"].split(",") if t.strip()) + "</div>")
        html(stats([("Süre", f'{info["seconds"]:.0f} sn'), ("Seed", info["seed"]), ("Model", info["model"]),
                    ("LoRA gücü", info["scale"]), ("Üretim", f'{info["generate_seconds"]:.0f} sn')]))
    elif info.get("engine") == "zincir":
        html(f'<div class="chips"><span class="chip genre">{STYLE_LABELS.get(info["style"], info["style"])}</span></div>')
        html(stats([("Süre", f'{info["seconds"]:.0f} sn'), ("Seed", info["seed"]),
                    ("Besteci adımı", f'{info["besteci_step"]:,}'.replace(",", ".")),
                    ("Sentezleyici adımı", f'{info["seslestirici_step"]:,}'.replace(",", ".")),
                    ("Üretim", f'{info["generate_seconds"]:.0f} sn')]))
    elif info.get("engine") == "v2b":
        html(f'<div class="chips"><span class="chip genre">{STYLE_LABELS.get(info["style"], info["style"])}</span></div>')
        html(stats([("Süre", f'{info["seconds"]:.0f} sn'), ("Seed", info["seed"]),
                    ("Model adımı", f'{info["model_step"]:,}'.replace(",", ".")),
                    ("Örnekleme", f'{info["steps"]} adım · CFG {info["cfg_scale"]}'),
                    ("Üretim", f'{info["generate_seconds"]:.0f} sn')]))
    else:
        html(chips(info["tags"]))
        html(stats([("Süre", f'{info["seconds"]:.0f} sn'), ("Seed", info["seed"]), ("CFG", info["cfg_scale"]),
                    ("Sıcaklık", info["temperature"]), ("Top-k", info["top_k"]),
                    ("Model adımı", f'{info.get("checkpoint_step", 0):,}'.replace(",", ".")),
                    ("Token süresi", f'{info.get("token_seconds", 0):.0f} sn')]))
    system = available[0] if len(available) == 1 else st.radio(
        "Ses sistemi", available, format_func=SYSTEMS.get, horizontal=True, key=f"system_{key}")
    path = os.path.join(folder, f"{system}.wav")
    holo_player(path, f"{os.path.basename(folder)} · {SYSTEMS[system]}")
    if st.toggle("Mel spektrogramını göster", key=f"spectrogram_{key}"):
        st.image(spectrogram_png(path, os.path.getmtime(path)), caption="Mel spektrogram (parlaklık = enerji)",
                 width="stretch")
    with open(path, "rb") as f:
        st.download_button("⬇ WAV indir", f.read(), file_name=f"{os.path.basename(folder)}_{system}.wav",
                           mime="audio/wav", key=f"dl_{key}")


# ---------- generation ----------

def make_track(checkpoint, tags, seconds, seed, sampling, systems, vocoder_name, griffin_lim_iters, name, status, bar):
    """Same steps and outputs as src/generate/generate_track.py, with live progress in the page."""
    status.html(equalizer("<b>Modeller yükleniyor…</b> bahçe filizleniyor"))
    model, renderer, cfg, step = load_models(checkpoint)
    vocoder = load_vocoder() if vocoder_name == "vocos" else None
    device, audio = renderer.device, audio_config()
    frames = round(seconds * FRAME_RATE)
    folder = os.path.join(out_dir(checkpoint), name)
    os.makedirs(folder, exist_ok=True)

    started = time.time()

    def progress(col, total):
        elapsed = time.time() - started
        bar.progress(col / total * 0.75, text=f"Notalar besteleniyor · {col}/{total} kare · "
                                               f"kalan ≈ {elapsed / col * (total - col):.0f} sn")

    status.html(equalizer("<b>Transformer besteliyor…</b> token'lar tek tek örnekleniyor"))
    generator = torch.Generator(device=device).manual_seed(seed)
    tokens = generate(model, tag_ids(tags, cfg["tag_vocab"], cfg["data"]["max_tags"]).to(device), frames,
                      sampling["cfg_scale"], sampling["temperature"], sampling["top_k"], generator, seconds,
                      progress=progress)[0]
    token_seconds = time.time() - started
    np.save(os.path.join(folder, "tokens.npy"), tokens.cpu().numpy().astype(np.uint16))

    render_seconds = {}
    for i, system in enumerate(systems):
        status.html(equalizer(f"<b>{SYSTEMS[system]} sese dönüştürüyor…</b> mel → {VOCODERS[vocoder_name]}"))
        bar.progress(0.75 + 0.25 * i / len(systems), text=f"{SYSTEMS[system]} çalışıyor")
        t0 = time.time()
        wav = to_audio(renderer.render(tokens, system, seed=seed), audio, vocoder, griffin_lim_iters)
        sf.write(os.path.join(folder, f"{system}.wav"), wav, audio["sample_rate"], subtype="PCM_16")
        render_seconds[system] = round(time.time() - t0, 1)
    bar.progress(1.0, text="Tamamlandı ✦")

    with open(os.path.join(folder, "info.json"), "w", encoding="utf-8") as f:
        json.dump({"tags": tags, "seconds": seconds, "frames": frames, "seed": seed, **sampling,
                   "checkpoint": checkpoint, "checkpoint_step": step, "vocoder": vocoder_name,
                   "griffin_lim_iters": griffin_lim_iters,
                   "token_seconds": round(token_seconds, 1), "render_seconds": render_seconds}, f, indent=2)
    return folder


def ace_models():
    return [k for k, (_, adapter, _) in ACE_MODELS.items()
            if not adapter or os.path.exists(os.path.join(adapter, "adapter_model.safetensors"))]


class GpuWorker:
    """app/gpu_isci.py in the ACE environment, started once per Streamlit server: it keeps the models of the ACE
    environment (ACE-Step, chain, v2b) on the GPU, so only the first track of an engine waits for loading."""

    def __init__(self):
        self.lock, self.proc = threading.Lock(), None

    def start(self):
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen(
                [ACE_PYTHON, os.path.join(APP_DIR, "gpu_isci.py")], cwd=ROOT, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"}, bufsize=1)

    def loaded(self):
        return self.proc is not None and self.proc.poll() is None

    def run(self, request, on_stage):
        """Send one request; calls on_stage(text) for every STAGE line; returns the info dict or raises RuntimeError."""
        with self.lock:
            self.start()
            self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            tail = []
            for line in self.proc.stdout:
                line = line.rstrip()
                if line.startswith("STAGE "):
                    on_stage(line[6:])
                elif line.startswith("DONE "):
                    return json.loads(line[5:])
                elif line.startswith("ERROR "):
                    raise RuntimeError("\n".join(tail[-10:] + [line[6:]]))
                elif line and not line.startswith("READY "):
                    tail = (tail + [line])[-12:]
            raise RuntimeError("\n".join(tail + ["GPU işçisi kapandı; bir sonraki üretimde yeniden başlar."]))


@st.cache_resource(show_spinner=False)
def gpu_worker():
    return GpuWorker()


def worker_track(request, label, progress, status, bar):
    status.html(equalizer(f"<b>Başlatılıyor…</b> {label}"))

    def on_stage(stage):
        status.html(equalizer(f"<b>{stage}…</b> {label}"))
        bar.progress(progress.get(stage, 0.5), text=stage)

    gpu_worker().run(request, on_stage)
    return request["out"]


def make_ace_track(model_key, caption, seconds, seed, name, status, bar):
    label, adapter, scale = ACE_MODELS[model_key]
    request = {"engine": "ace", "caption": caption, "seconds": seconds, "seed": seed, "out": os.path.join(ACE_OUT, name),
               "model": label, "adapter": adapter, "scale": scale}
    return worker_track(request, label, {"Model yükleniyor": 0.05, "LoRA yükleniyor": 0.35, "Besteleniyor": 0.45,
                                         "Tamamlandı": 1.0}, status, bar)


def make_zincir_track(style, seed, name, status, bar):
    request = {"engine": "zincir", "style": style, "seed": seed, "out": os.path.join(ZINCIR_OUT, name)}
    return worker_track(request, "kaskad", {"Model yükleniyor": 0.05, "Notalar besteleniyor": 0.4,
                                                        "Seslendiriliyor": 0.8, "Tamamlandı": 1.0}, status, bar)


def make_v2b_track(style, seed, name, status, bar):
    request = {"engine": "v2b", "style": style, "seed": seed, "out": os.path.join(V2B_OUT, name)}
    return worker_track(request, "hizalanmış model", {"Model yükleniyor": 0.05, "Besteleniyor": 0.4,
                                                          "Sese çevriliyor": 0.9, "Tamamlandı": 1.0}, status, bar)


def apply_preset():
    choice = st.session_state.get("preset")
    if choice:
        for group in GROUPS:
            st.session_state[f"tags_{group}"] = [t for t in PRESETS.get(choice, []) if t.startswith(group + ":")]


def default_name(tags):
    stem = "_".join(t.split(":")[1] for t in tags[:3]) or "serbest"
    return f"{re.sub(r'[^a-z0-9_]', '', stem)}_{datetime.now():%Y%m%d-%H%M%S}"


def model_sampling(checkpoint):
    """The sampling setting the checkpoint's experiment generates and is evaluated with (train section of its config)."""
    tcfg = run_config(checkpoint)["train"]
    return {"cfg_scale": float(tcfg["cfg_scale"]), "temperature": float(tcfg["temperature"]), "top_k": int(tcfg["top_k"])}


def load_model_sampling():
    """Put the sliders on the selected checkpoint's own setting (on checkpoint change and on the reset button)."""
    st.session_state.update(model_sampling(st.session_state["checkpoint"]))


# ---------- page ----------

inject_theme()
hero()

if not torch.cuda.is_available():
    st.error("CUDA bulunamadı; üretim GPU gerektiriyor.")
    st.stop()
engine = st.sidebar.radio("Yol", list(ENGINES), format_func=ENGINES.get, key="engine",
                          help="Sıfırdan: bu projede sıfırdan eğitilen model. Hazır: ACE-Step 1.5, "
                               "verimizle LoRA ince ayarı yapılmış hâli. Sembolik temsil hizalama: yalnızca stilden "
                               "ses üreten DiT, eğitimde piano roll'a hizalandı (MIDI-REPA). Kaskad: besteci notaları "
                               "yazar, nota koşullu sentezleyici sese çevirir.")


def seed_input():
    """Her üretimde yeni rastgele tohum; kullanılan değer parçanın info.json dosyasında ve sonuç kartında yazar."""
    return random.randint(0, 99999)


LOAD_NOTE = ("Modeller ilk üretimde yüklenir ve arayüz açık kaldıkça GPU'da kalır; sonraki üretimler beklemeden "
             "başlar. ACE-Step'e geçince kaskad ve hizalanmış model boşaltılır (ve tersi).")
STYLE_ENGINES = {  # engine: (out folder, sidebar caption, make function, warning, footer)
    "zincir": (ZINCIR_OUT, "Besteci → nota koşullu sentezleyici, ikisi de en iyi kayıt.", make_zincir_track,
               "Test setindeki kör dinlemede (8 Aralık 2026, 30 grup) kaskad melodide hizalanmış modelin "
               "gerisinde kaldı: 2,13 / 2,83 (Holm p = 0,017). Sentezleyici notaları doğru çalıyor; sorunun "
               "kaynağı bestecinin yazdığı notalar (gerçek notalarla aynı sentezleyici 4,17 aldı).",
               "Kaskad: piano roll difüzyonu besteci + nota koşullu sentezleyici (ACE VAE)"),
    "v2b": (V2B_OUT, "acik_ortuk_karsilastirma · en iyi kayıt (EMA) · 120,2M parametre.", make_v2b_track,
            "Test setindeki kör dinlemede (8 Aralık 2026, 30 grup) üretimde nota girdisi almayan sistemler içinde "
            "melodisi en iyi olan: 2,83 (kaskad 2,13, sıfırdan 1,83; gerçek müzik 4,77).",
            "Sembolik temsil hizalama: yalnızca stil koşullu DiT + MIDI-REPA (ACE VAE gizil uzayı)"),
}

if engine in STYLE_ENGINES:
    out_root, model_caption, make_fn, warning, footer = STYLE_ENGINES[engine]
    if not os.path.exists(ACE_PYTHON):
        st.error("ACE ortamı bulunamadı (tools/acestep_env); bu model o ortamda çalışıyor.")
        st.stop()
    with st.sidebar:
        st.markdown("## 🎛️ Model")
        st.caption(model_caption)
        seed = seed_input()
        st.caption(LOAD_NOTE)

    generate_tab, gallery_tab = st.tabs(["🎼  Üret", "🎧  Galeri"])
    with generate_tab:
        with st.container(key="holo-card-compose"):
            card_title("♫", "Stil seç")
            (st.warning if engine == "zincir" else st.info)(warning)
            st.caption("Dinleme testiyle aynı ayar · 20 sn · 48 kHz mono · süre sabit (model 30 sn'lik pencereyle "
                       "eğitildi, ortadaki 5–25 sn tutulur)")
            styles = list(STYLE_LABELS)
            st.session_state.setdefault(f"{engine}_style", "jazz")
            style = st.selectbox("🎷 Müzik türü", styles, format_func=STYLE_LABELS.get, key=f"{engine}_style")
            name = st.text_input("Klasör adı", placeholder=default_name([f"genre:{style}"]),
                                 help=f"Çıktılar {out_root}/<ad>/ altına kaydedilir.", key=f"{engine}_name")
            go = st.button("✦  BESTELE  ✦", type="primary", width="stretch")
        if go:
            name = re.sub(r"[^\w\-]", "_", name.strip()) or default_name([f"genre:{style}"])
            with st.container(key="holo-card-progress"):
                status, bar = st.empty(), st.progress(0.0, text="Hazırlanıyor")
                try:
                    folder = make_fn(style, int(seed), name, status, bar)
                except RuntimeError as error:
                    status.empty()
                    st.error("Üretim başarısız oldu (GPU belleği yetmemiş olabilir). Son satırlar:")
                    st.code(str(error) or "çıktı yok")
                    st.stop()
                status.empty()
            st.session_state[f"{engine}_last"] = folder
            ready_banner()
        last = st.session_state.get(f"{engine}_last")
        if last and os.path.exists(os.path.join(last, "info.json")):
            with st.container(key="holo-card-result"):
                card_title("♬", f"Yeni parça · {os.path.basename(last)}")
                track_view(last, "last")
    with gallery_tab:
        tracks = generated_tracks(out_root)
        with st.container(key="holo-card-gallery"):
            card_title("♪", f"Üretilen parçalar ({len(tracks)})")
            if tracks:
                pick = st.selectbox("Parça", tracks, format_func=os.path.basename)
                track_view(pick, "gallery")
            else:
                st.caption(f"{out_root}/ altında henüz parça yok.")
    html(f'<div class="footer">♪ {footer} ♪</div>')
    st.stop()

if engine == "ace":
    if not os.path.exists(ACE_PYTHON):
        st.error("ACE-Step ortamı bulunamadı (tools/acestep_env).")
        st.stop()
    with st.sidebar:
        st.markdown("## 🎛️ Model")
        ace_model = ace_models()[0]  # LoRA v2, yarım güç: dinleme sonrası seçilen ayar
        st.caption(f"Model: {ACE_MODELS[ace_model][0]}")
        seed = seed_input()
        st.caption(LOAD_NOTE)

    generate_tab, gallery_tab = st.tabs(["🎼  Üret", "🎧  Galeri"])
    with generate_tab:
        with st.container(key="holo-card-compose"):
            card_title("♫", "Parçanı tarif et")
            st.caption("ACE-Step 1.5 turbo · 8 adım · enstrümantal · 48 kHz stereo")
            styles = list(ACE_STYLE_TEXT)
            st.session_state.setdefault("ace_style", "jazz")
            style = st.selectbox("🎷 Müzik türü", styles, format_func=STYLE_LABELS.get, key="ace_style")
            extra = st.text_input("Ek tarif (İngilizce, virgülle)", key="ace_extra", placeholder="piano, calm, relaxing",
                                  help="Eğitim altyazıları gibi tür, enstrüman ve ruh hali kelimeleri.")
            caption = ", ".join(dict.fromkeys([ACE_STYLE_TEXT[style], "instrumental",
                                               *[t.strip() for t in extra.split(",") if t.strip()]]))
            st.caption(f"Modele giden metin: `{caption}`")
            col_len, col_name = st.columns([2, 1])
            seconds = col_len.slider("⏱️ Süre (saniye)", 10, 600, 30, 5,
                                     help="ACE-Step 1.5'in desteklediği en uzun süre 600 sn (10 dk). "
                                          "Dinleme testleri 30 saniyelik üretimlerle yapıldı.")
            name = col_name.text_input("Klasör adı", placeholder=default_name([f"genre:{style}"]),
                                       help=f"Çıktılar {ACE_OUT}/<ad>/ altına kaydedilir.")
            go = st.button("✦  BESTELE  ✦", type="primary", width="stretch")
        if go:
            name = re.sub(r"[^\w\-]", "_", name.strip()) or default_name([f"genre:{style}"])
            with st.container(key="holo-card-progress"):
                status, bar = st.empty(), st.progress(0.0, text="Hazırlanıyor")
                try:
                    folder = make_ace_track(ace_model, caption, float(seconds), int(seed), name, status, bar)
                except RuntimeError as error:
                    status.empty()
                    st.error("Üretim başarısız oldu (GPU belleği yetmemiş olabilir). Son satırlar:")
                    st.code(str(error) or "çıktı yok")
                    st.stop()
                status.empty()
            st.session_state["ace_last"] = folder
            ready_banner()
        if st.session_state.get("ace_last") and os.path.exists(os.path.join(st.session_state["ace_last"], "info.json")):
            with st.container(key="holo-card-result"):
                card_title("♬", f"Yeni parça · {os.path.basename(st.session_state['ace_last'])}")
                track_view(st.session_state["ace_last"], "last")
    with gallery_tab:
        tracks = generated_tracks(ACE_OUT)
        with st.container(key="holo-card-gallery"):
            card_title("♪", f"Üretilen parçalar ({len(tracks)})")
            if tracks:
                pick = st.selectbox("Parça", tracks, format_func=os.path.basename)
                track_view(pick, "gallery")
            else:
                st.caption(f"{ACE_OUT}/ altında henüz parça yok.")
    html('<div class="footer">♪ ACE-Step 1.5 turbo (DiT, flow matching) + LoRA ince ayarı ♪</div>')
    st.stop()

found = checkpoints()
if not found:
    st.error("experiments/transformer*/checkpoints/ altında checkpoint bulunamadı. Önce src/train/train_transformer.py çalışmalı.")
    st.stop()

with st.sidebar:
    st.markdown("## 🎛️ Model")
    # Seçtirilen ayar yok: eğitimde ve dinleme testlerinde kullanılan model ve ayarlar sabit.
    checkpoint = PREFERRED_CHECKPOINT if PREFERRED_CHECKPOINT in found else next(
        (p for p in found if p.endswith("best.pt")), found[0])
    cfg = run_config(checkpoint)
    systems = ["renderer"]  # flow renderer; VQ-VAE dekoder yalnızca deneylerde karşılaştırma içindi
    recommended = model_sampling(checkpoint)  # modelin kendi eğitim ayarı: CFG, sıcaklık, top-k
    cfg_scale, temperature, top_k = recommended["cfg_scale"], recommended["temperature"], recommended["top_k"]
    vocoder_name, griffin_lim_iters = "vocos", 64
    st.caption(f"Model: {checkpoint_label(checkpoint)}")
    st.caption("Ayarlar sabit: eğitimde seçilen CFG, sıcaklık ve top-k; Vocos ses çevirici.")
    seed = seed_input()

generate_tab, gallery_tab = st.tabs(["🎼  Üret", "🎧  Galeri"])

with generate_tab:
    with st.container(key="holo-card-compose"):
        card_title("♫", "Parçanı tarif et")
        vocab = cfg["tag_vocab"]
        style_only = cfg["data"].get("condition") == "style"
        if checkpoint == PREFERRED_CHECKPOINT:
            st.caption("Ton kaydırılmış kopyalarla eğitilen model · 100.000 adım · validation loss 4,7916")
        presets = [k for k, v in PRESETS.items() if set(v) <= set(vocab)]  # a style-only model knows only genre tags
        if presets:
            st.pills("Hazır tarifler", presets, key="preset", on_change=apply_preset)
        tags = []
        if style_only:
            options = [t for t in vocab if t.startswith("genre:")]
            if st.session_state.get("style_tag") not in options:
                st.session_state["style_tag"] = "genre:jazz" if "genre:jazz" in options else options[0]
            tags = [st.selectbox("🎷 Müzik türü", options, key="style_tag",
                                 format_func=lambda t: STYLE_LABELS.get(t.split(":")[1], t.split(":")[1]))]
        else:
            cols = st.columns(3)
            for col, (group, (label, icon)) in zip(cols, GROUPS.items()):
                options = [t for t in vocab if t.startswith(group + ":")]
                if not options:
                    continue
                # tags chosen under another checkpoint may be missing from this one's vocabulary
                st.session_state[f"tags_{group}"] = [t for t in st.session_state.get(f"tags_{group}", []) if t in options]
                tags += col.multiselect(f"{icon} {label}", options,
                                        format_func=lambda t: t.split(":")[1], key=f"tags_{group}",
                                        placeholder="Seç…")
        lowest = max(10, int(np.ceil(min_seconds(cfg))))
        col_len, col_name = st.columns([2, 1])
        highest = int(cfg["model"]["max_seconds"])  # the longest track length the model's timing input covers
        seconds = col_len.slider("⏱️ Süre (saniye)", lowest, highest, min(60, highest), 5,
                                 help=f"Model, en az 1 dk uzunluğundaki tam parçalarla eğitildi (ortanca parça 3,6 dk). "
                                      f"Süre girdisi en çok {highest} sn ({highest // 60} dk) için tanımlı; "
                                      "uzadıkça parça tutarlılığını korumak zorlaşır.")
        name = col_name.text_input("Klasör adı", placeholder=default_name(tags),
                                   help=f"Çıktılar {out_dir(checkpoint)}/<ad>/ altına kaydedilir.")
        go = st.button("✦  BESTELE  ✦", type="primary", width="stretch")

    if go:
        name = re.sub(r"[^\w\-]", "_", name.strip()) or default_name(tags)
        with st.container(key="holo-card-progress"):
            status, bar = st.empty(), st.progress(0.0, text="Hazırlanıyor")
            try:
                folder = make_track(checkpoint, tags, float(seconds), int(seed),
                                    {"cfg_scale": cfg_scale, "temperature": temperature, "top_k": top_k},
                                    systems, vocoder_name, griffin_lim_iters, name, status, bar)
            except torch.cuda.OutOfMemoryError:
                status.empty()
                st.error("GPU belleği yetmedi. Arka planda başka bir üretim/eğitim çalışıyorsa bitmesini bekle "
                         "veya süreyi kısalt.")
                st.stop()
            status.empty()
        st.session_state["last"] = folder
        ready_banner()

    if st.session_state.get("last") and os.path.exists(os.path.join(st.session_state["last"], "info.json")):
        with st.container(key="holo-card-result"):
            card_title("♬", f"Yeni parça · {os.path.basename(st.session_state['last'])}")
            track_view(st.session_state["last"], "last")

with gallery_tab:
    tracks = generated_tracks(out_dir(checkpoint))
    with st.container(key="holo-card-gallery"):
        card_title("♪", f"Üretilen parçalar ({len(tracks)})")
        if tracks:
            pick = st.selectbox("Parça", tracks, format_func=os.path.basename)
            track_view(pick, "gallery")
        else:
            st.caption(f"{out_dir(checkpoint)}/ altında henüz tamamlanmış parça yok.")

    samples = sorted(glob.glob(os.path.join(experiment_dir(checkpoint), "samples", "step_*", "*.wav")))
    if samples:
        with st.container(key="holo-card-samples"):
            card_title("𝄢", "Eğitim sırasındaki örnekler")
            st.caption("Her doğrulama adımında modelin aynı tariflerle ürettiği kısa örnekler; "
                       "eğitim ilerledikçe nasıl geliştiğini dinleyebilirsin.")
            steps = sorted({os.path.basename(os.path.dirname(p)) for p in samples})
            col_step, col_file = st.columns(2)
            step = col_step.select_slider("Adım", steps, value=steps[-1], format_func=lambda s: f"{int(s[5:]):,}".replace(",", "."))
            files = [p for p in samples if os.path.basename(os.path.dirname(p)) == step]
            sample = col_file.selectbox("Örnek", files, format_func=lambda p: os.path.basename(p)[:-4].replace("_", " "))
            holo_player(sample, f"adım {int(step[5:]):,} · {os.path.basename(sample)[:-4]}".replace(",", "."))

html('<div class="footer">♪ VQ-VAE (RVQ×4) → Transformer → Flow Matching renderer → Vocos ♪</div>')
