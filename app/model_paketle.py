"""Arayüzün çalışması için gereken eğitilmiş ağırlıkları, GitHub Release'e yüklenecek küçük zip'lere paketler.

Eğitim checkpoint'leri optimizer ve diskriminatör gibi üretimde gereksiz şeyler de taşır (ör. Vocos 628 MB). Burada yalnızca
arayüzün okuduğu anahtarlar saklanır; değerler değiştirilmez, yani üretim aynı sonucu verir. Zip'lerin içindeki yollar proje
köküne göre yazılır; açınca dosyalar arayüzün beklediği yere düşer.

    python app/model_paketle.py            # paket/ klasörüne dört zip ve SHA256.txt yazar

Çıkan zip'ler GitHub'da bir Release'e yüklenir; `python app/modelleri_indir.py` onları indirir.
"""
import hashlib
import json
import os
import re
import sys
import zipfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paket")

# zip adı -> [(dosya yolu, tutulacak anahtarlar ya da None = dosyayı olduğu gibi kopyala)]
PAKETLER = {
    "sifirdan": [  # VQ-VAE + Transformer + flow renderer + Vocos
        ("experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt", ["model", "config", "step"]),
        ("experiments/renderer_flow_main/checkpoints/best.pt", ["ema", "config", "step"]),
        ("experiments/vqvae_rvq4_x4_main/checkpoints/best.pt", ["model", "config", "step"]),
        ("experiments/vocos_main/checkpoints/best.pt", ["gen", "config", "audio", "band_mean", "band_std", "step"]),
    ],
    "hizalama": [("experiments/acik_ortuk_karsilastirma/checkpoints/best.pt", ["ema", "step"])],
    "kaskad": [("experiments/iki_asamali_zincir/asama1_seslestirici/checkpoints/best.pt", ["ema", "step"]),
               ("experiments/iki_asamali_zincir/asama2_besteci/checkpoints/best.pt", ["ema", "step"])],
    "lora": [("experiments/hazir_model_pilotu/v2/aday_adaptorler/ep100/adapter_model.safetensors", None),
             ("experiments/hazir_model_pilotu/v2/aday_adaptorler/ep100/adapter_config.json", "adapter_config")],
}
KISISEL = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"']+", re.IGNORECASE)


def temizle(deger):
    """Yapılandırmadaki yerel kullanıcı klasörü yollarını göreli yola çevirir (kişisel bilgi sızmasın)."""
    if isinstance(deger, str):
        return KISISEL.sub("<kullanici>", deger)
    if isinstance(deger, dict):
        return {k: temizle(v) for k, v in deger.items()}
    if isinstance(deger, (list, tuple)):
        return type(deger)(temizle(v) for v in deger)
    return deger


def hazirla(yol, anahtarlar, hedef):
    kaynak = os.path.join(ROOT, yol)
    if not os.path.exists(kaynak):
        raise SystemExit(f"bulunamadı: {yol}")
    os.makedirs(os.path.dirname(hedef), exist_ok=True)
    if anahtarlar is None:
        with open(kaynak, "rb") as f, open(hedef, "wb") as g:
            g.write(f.read())
    elif anahtarlar == "adapter_config":
        with open(kaynak, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["base_model_name_or_path"] = "acestep-v15-turbo"
        with open(hedef, "w", encoding="utf-8") as g:
            json.dump(cfg, g, indent=2)
    else:
        durum = torch.load(kaynak, map_location="cpu", weights_only=False)
        eksik = [k for k in anahtarlar if k not in durum and k != "step"]
        if eksik:
            raise SystemExit(f"{yol}: eksik anahtar {eksik}")
        torch.save(temizle({k: durum[k] for k in anahtarlar if k in durum}), hedef)
    return os.path.getsize(hedef)


def main():
    secilen = sys.argv[1:] or list(PAKETLER)
    os.makedirs(OUT, exist_ok=True)
    ozetler = []
    for ad in secilen:
        gecici = os.path.join(OUT, "_" + ad)
        zip_yolu = os.path.join(OUT, f"music-garden-{ad}.zip")
        with zipfile.ZipFile(zip_yolu, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for yol, anahtarlar in PAKETLER[ad]:
                hedef = os.path.join(gecici, yol)
                boyut = hazirla(yol, anahtarlar, hedef)
                z.write(hedef, yol)
                print(f"  {ad}: {yol}  {boyut / 1048576:.0f} MB")
                os.remove(hedef)
        h = hashlib.sha256()
        with open(zip_yolu, "rb") as f:
            for blok in iter(lambda: f.read(1 << 20), b""):
                h.update(blok)
        ozetler.append(f"{h.hexdigest()}  {os.path.basename(zip_yolu)}")
        print(f"{os.path.basename(zip_yolu)}: {os.path.getsize(zip_yolu) / 1048576:.0f} MB")
    with open(os.path.join(OUT, "SHA256.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ozetler) + "\n")
    print("\n".join(ozetler))


if __name__ == "__main__":
    main()
