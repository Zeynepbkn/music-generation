"""Eğitilmiş modellerin ağırlıklarını GitHub Release'ten indirir ve proje köküne açar.

    python app/modelleri_indir.py sifirdan          # ilk sıfırdan sistem (VQ-VAE + Transformer + flow renderer + Vocos)
    python app/modelleri_indir.py hizalama kaskad   # birden fazla
    python app/modelleri_indir.py hepsi

Paketler:
  sifirdan  ~320 MB  Sıfırdan model (Transformer) yolu
  hizalama  ~430 MB  Sembolik temsil hizalama (MIDI-REPA) yolu
  kaskad    ~850 MB  Kaskad: besteci -> sentezleyici yolu
  lora      ~65 MB   ACE-Step 1.5 için LoRA adaptörü (hazır modelin kendisi bunun içinde değil)

İndirilen her dosyanın SHA-256 özeti kontrol edilir.
"""
import hashlib
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SURUM = "modeller-v1"
URL = "https://github.com/Zeynepbkn/music-generation/releases/download/" + SURUM + "/music-garden-{ad}.zip"
OZET = {
    "sifirdan": "49b13c7fd5b4492b9397e7669ce639540345810020e2bb345c281a032399f3c3",
    "hizalama": "46a87a983c012bb678d3f041ed28a009ec5ceb281c0877b50e40c6adc846f862",
    "kaskad": "54c8a4c92285aef24776da0590e1d5b952119b805c60b70e5cc80eb3370aa455",
    "lora": "d806f352614ae586dd187469f4951cd3d645c4f3ab9f910f0bb92231502580e7",
}


def indir(ad):
    hedef = os.path.join(ROOT, "paket", f"music-garden-{ad}.zip")
    os.makedirs(os.path.dirname(hedef), exist_ok=True)
    if not (os.path.exists(hedef) and ozet(hedef) == OZET[ad]):
        print(f"{ad}: indiriliyor ({URL.format(ad=ad)})")
        try:
            urllib.request.urlretrieve(URL.format(ad=ad), hedef, reporthook=ilerleme)
        except Exception as hata:
            raise SystemExit(f"\nİndirilemedi: {hata}\nRelease '{SURUM}' henüz yayımlanmamış olabilir: "
                             "https://github.com/Zeynepbkn/music-generation/releases")
        print()
    if ozet(hedef) != OZET[ad]:
        raise SystemExit(f"{ad}: SHA-256 özeti tutmuyor, dosya bozuk ya da farklı bir sürüm.")
    with zipfile.ZipFile(hedef) as z:
        yeni = 0
        for ad_dosya in z.namelist():
            if os.path.exists(os.path.join(ROOT, ad_dosya)):
                continue  # senin dosyanın üstüne yazılmaz
            z.extract(ad_dosya, ROOT)
            yeni += 1
        print(f"{ad}: {yeni} dosya açıldı" + (f", {len(z.namelist()) - yeni} dosya zaten vardı" if yeni < len(z.namelist()) else ""))


def ozet(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def ilerleme(sayac, blok, toplam):
    if toplam > 0:
        print(f"\r  %{min(100, sayac * blok * 100 // toplam)}", end="", flush=True)


if __name__ == "__main__":
    istenen = sys.argv[1:]
    if not istenen or istenen == ["hepsi"]:
        istenen = list(OZET)
    bilinmeyen = [a for a in istenen if a not in OZET]
    if bilinmeyen:
        raise SystemExit(f"Bilinmeyen paket: {bilinmeyen}. Seçenekler: {', '.join(OZET)} ya da hepsi")
    for ad in istenen:
        indir(ad)
    print("Tamam. Arayüz: streamlit run app/studio.py")
