# Az Veriyle Müzik Üretiminde Melodi: Kaskad mı, Sembolik Temsil Hizalama mı?

Az veriyle (3.001 enstrümantal parça, 202,6 saat) ve tek bir tüketici GPU'suyla (RTX 5060 Ti, 16 GB) müzik
üreten modeller inandırıcı bir tını üretebiliyor, ama dinleyicinin takip edebileceği bir **melodi** üretemiyor. Bu
repo, bu sorunu çözmek için modele nota bilgisi vermenin iki yolunu aynı veri, omurga ve VAE ile karşılaştıran çalışmanın kodunu,
deneylerini ve makalesini içerir.

> **Kısa cevap:** Bir kayıttan çıkarılmış notalar verildiğinde sentezleyici, hizalanmış modelden daha yüksek melodi puanı aldı.
> Notaları da modelin yazması gerektiğinde kaskad, hizalanmış modelin gerisinde kaldı. Sonuçlar tek dinleyiciye (yazar) ve
> sistem başına tek eğitime dayanır; hizalama kaybının kendi etkisi ayrıca ölçülmedi.

Bütün deneylerin ayrıntıları:
[docs/makale_deneyler.md](docs/makale_deneyler.md).

---

## Problem

Önce her şeyi sıfırdan eğittiğimiz bir sistem kurduk. Ürettiği müzikte tını vardı, melodi yoktu: kör dinleme testinde
melodi puanı 5 üzerinden **1,83**, gerçek müzik ise **4,77** aldı.

Literatürde bunun bilinen çaresi, modele **sembolik (nota) bilgi** vermek. Bunun iki yolu var:

```mermaid
flowchart LR
    subgraph H["Sembolik temsil hizalama (symbolic representation alignment)"]
        direction LR
        S2(["Stil"]) --> D["Hizalanmış model<br/>(aligned model)"]
        D --> V2["Donmuş VAE<br/>çözücü"] --> A2(["Ses"])
        R[/"Piano roll<br/>yalnızca eğitimde"/] -.->|"hizalama kaybı"| D
    end
    subgraph K["Kaskad yolu (cascaded route)"]
        direction LR
        S1(["Stil"]) --> C["Besteci<br/>(composer)"]
        C -->|"piano roll"| SY["Nota koşullu sentezleyici<br/>(note-conditioned synthesizer)"]
        SY --> V1["Donmuş VAE<br/>çözücü"] --> A1(["Ses"])
    end
```

- **Kaskad yolu:** Üretim sırasında notalardan geçilir. Önce bir *besteci* notaları yazar, sonra bir *nota koşullu
  sentezleyici* bu notaları sese çevirir (Wave2Midi2Wave, spectrogram diffusion).
- **Sembolik temsil hizalama:** Üretim sırasında nota yoktur. Eğitim sırasında modelin bir ara katmanı nota
  rulosuna hizalanır (MIDI-REPA). Model yalnızca stil etiketiyle üretir.

İki yolun her birinin bilinen bir zayıflığı var: kaskadda ilk aşamanın hataları ikinciye taşınır; hizalamada ise
melodiyi model yine kendisi bulmak zorundadır. Bu iki yol daha önce aynı veri, aynı model boyutu ve aynı ses
kodlayıcıyla, kör dinleme testinde karşılaştırılmamıştı.

## Araştırma soruları

| | Soru | Ne ölçülüyor? |
|---|---|---|
| **RQ1** | Bir kayıttan çıkarılmış notalar verildiğinde sentezleyici daha iyi melodi verir mi? | Bileşen düzeyi: ikinci aşama, kayıtlı müziğin notalarıyla ne yapıyor? |
| **RQ2** | Notaları da model yazmak zorunda olduğunda kaskad daha iyi melodi verir mi? | Sistem düzeyi: iki sistem de yalnızca stil etiketi alır (kaskadın parametresi iki kat) |

## Deney tasarımı

Bütün üreticiler aynı DiT omurgasını (diffusion transformer backbone, ~120M parametre) kullanır, aynı veriyle
rastgele başlangıçtan eğitilir ve sesleri aynı donmuş VAE (ACE-Step 1.5) çözer. Hizalama kaybı olmayan bir
kontrol modeli eğitilmedi; karşılaştırma tamamlanmış sistemler arasındadır.

```mermaid
flowchart LR
    DATA[("3.597 enstrümantal parça<br/>10 stil, sanatçıya göre bölündü")]
    DATA --> TR["Eğitim seti<br/>3.001 parça, 202,6 sa"]
    DATA --> VA["Doğrulama seti<br/>299 parça, ön deneyler"]
    DATA --> TE[("Test seti, 297 parça<br/>son karşılaştırmaya<br/>kadar mühürlü")]
    PRE["Ön kayıt<br/>karar kuralları test seti<br/>kullanılmadan önce yazıldı"] -.-> GEN
    TR --> GEN["Üç model, her biri 22–26 sa<br/>hizalanmış model, sentezleyici,<br/>besteci (aynı DiT omurgası)"]
    GEN --> SON
    TE --> SON
    subgraph SON["Son karşılaştırma (test seti)"]
        direction TB
        LIS["Kör dinleme testi<br/>30 grup × 5 kesit"] --> DEC["RQ1 ve RQ2'nin cevabı<br/>(Wilcoxon + Holm)"]
        OBJ["Nesnel ölçümler<br/>sistem başına 297 kesit"] --> EXP["Melodi nerede<br/>kayboluyor?"]
    end
```

- **Ön kayıt:** Karar kuralları, eşikler ve seed'ler test seti kullanılmadan önce yazıldı. Belge yereldi, herkese açık bir
  kayıt sistemine konmadı. Bütün değişiklikler: [on_kayit_karar_kurali.md](experiments/acik_ortuk_karsilastirma/on_kayit_karar_kurali.md).
- **Kör dinleme:** Her grupta beş kesit (gerçek, sentezleyici + transkripsiyon notaları, kaskad, hizalanmış model, sıfırdan
  sistem) rastgele harflerle ve karışık sırayla, ses yüksekliği eşitlenerek dinlendi.
- **Nesnel ölçümler:** FAD-VGGish, FAD-CLAP, KAD, KL-PaSST, Audiobox Aesthetics, transkripsiyon F1 (note F1, frame F1),
  overlapped area (OA) ve ezberleme kontrolü. Kararlara girmezler; farkın nereden geldiğini gösterirler.

## Sonuçlar

Bütün sonuçlar mühürlü **test setinde** ölçüldü.

### Kör dinleme testi (1–5, 30 grup)

![Ortalama melodi ve ses kalitesi puanları](docs/gorseller/dinleme_puanlari.png)

| Sistem | Melodi | Ses kalitesi |
|---|---|---|
| Gerçek müzik | 4,77 | 4,80 |
| Sentezleyici + transkripsiyon notaları | **4,17** | 3,57 |
| Hizalanmış model | **2,83** | 2,60 |
| Kaskad (besteci → sentezleyici) | 2,13 | 1,97 |
| Sıfırdan sistem | 1,83 | 1,67 |

### Ön kayıtlı kararlar

![Grup başına melodi farkları](docs/gorseller/melodi_farklari.png)

| Hipotez | Fark | Ortalama [%95 GA] | Holm p | Karar |
|---|---|---|---|---|
| **H1 (RQ1)** | Sentezleyici (transkripsiyon notaları) − hizalanmış model | +1,33 [0,87, 1,77] | 0,0002 | Kaskad yolu daha iyi |
| **H2 (RQ2)** | Kaskad − hizalanmış model | −0,70 [−1,17, −0,17] | 0,017 | Hizalama daha iyi |

### Melodi nerede kayboluyor?

```mermaid
flowchart LR
    RN["Transkripsiyon notaları"] --> S1["Sentezleyici"] --> R1["Melodi 4,17<br/>note F1 0,510"]
    CN["Bestecinin notaları"] --> S2["Aynı sentezleyici"] --> R2["Melodi 2,13<br/>note F1 0,466"]
    VAE["Gerçek ses → VAE → ses<br/>(VAE reconstruction)"] --> R3["note F1 0,507<br/>referans değer"]
```

- Sentezleyicinin ortalama note F1 değeri VAE yeniden üretimine yakın (0,510 ve 0,507; fark +0,003 [−0,007, 0,014]). VAE
  değeri bir referanstır, üst sınır değildir. Bu yakınlık yalnızca Basic Pitch ile görülüyor: bağımsız YourMT3+ ile sentezleyici
  referansın altında kalıyor (0,246 ve 0,333).
- Bestecinin notaları, ses modeli olmadan bakıldığında yoğunluk ve aralık büyüklüğü bakımından transkripsiyon notalarına benziyor, ama
  ritmik düzeni, tona uyumu ve motif tekrarı daha zayıf. Sade bir tonla çalındığında da geride kaldı (2,40'a karşı 4,00).
- Sentezleyici, girdisindeki hataları düzeltmiyor, olduğu gibi çalıyor; bestelenmiş notalarda biraz zayıflıyor (note F1 0,466). Kaybın iki aşama arasındaki payı ayrılamıyor.
- Dağılım ölçümleri (FAD, KAD, KL-PaSST) yalnızca stil etiketiyle üreten sistemleri dinleyiciyle aynı sıraladı, ama
  sentezleyiciyi hizalanmış modelin gerisine koydu.

Bu ek analizlerin planı, kodu ve sonuçları: [experiments/revizyon_analizleri/](experiments/revizyon_analizleri/).

## Bu çalışma nasıl ilerledi?

```mermaid
flowchart LR
    A["<b>1. Sıfırdan sistem</b><br/>melodi 1,65–2,15"] --> B["<b>2. Hazır VAE + kendi DiT'imiz</b><br/>tını iyileşti, melodi gelmedi"]
    B --> C["<b>3. Nota bilgisi: iki yol</b><br/>ön deneyler"]
    C --> D["<b>4. Sorunlar düzeltildi</b><br/>rulo gecikmesi, körleme"]
    D --> E["<b>5. Test seti</b><br/>RQ1: kaskad +1,33<br/>RQ2: hizalama üstün"]
    B -.-> F["Referans: ACE-Step 1.5<br/>+ LoRA ince ayarı"]
```

### Sıfırdan sistem

Önceden eğitilmiş hiçbir bileşen içermeyen ilk sistem (toplam ~89M parametre):

```mermaid
flowchart LR
    ST(["Stil etiketi"]) --> T["Transformer<br/>43,1M"] -->|"RVQ token'ları"| R["Flow-matching modeli<br/>14,9M"] -->|"mel"| VO["Vocos vokoder<br/>13,6M, GAN"] --> AU(["Ses"])
    MEL[/"Mel spektrogram"/] --> VQ["VQ-VAE kodlayıcı<br/>17,7M"] -.->|"eğitim için token"| T
```

## Sınırlılıklar

- **Tek dinleyici:** Bütün kör dinlemeleri tek kişi, projenin yazarı yaptı. Dinleme testi önerileri yaklaşık 20
  dinleyici öneriyor; sonuçlar bağımsız dinleyicilerle tekrarlanmalı.
- **Tek eğitim:** Her sistem 16 GB'lık tek bir GPU'da bir kez (22–26 saat) eğitildi; bu bütçeyle tohum tekrarı
  yapılamadı.
- **Kontrol modeli yok:** Aynı boyutta, hizalama kaybı olmayan bir model eğitilmedi; hizalamanın kendi etkisi bilinmiyor.
- **Tek besteci:** H2 bu besteci ve bu veri ölçeği için geçerli, kaskad yolunun geneli için değil.
- **Ölçek:** Eğitim verisi MIDI-REPA'nınkinin yaklaşık 1/15'i; 20 saniyelik kesitler uzun yapıyı ölçmüyor.

## Arayüz: Music Garden

Karşılaştırılan sistemlerle parça üretip dinlemek için bir Streamlit arayüzü var.

![Music Garden arayüzü: sol menüde yol, ortada tür seçimi ve BESTELE düğmesi](docs/gorseller/arayuz.png)

### Hızlı başlangıç (başka bir bilgisayarda)

Gerekenler: NVIDIA GPU (CUDA), Python 3.12, git. Arayüz 16 GB ekran kartında denendi.

```bash
# 1) Kodu indir
git clone https://github.com/Zeynepbkn/music-generation.git
cd music-generation

# 2) Ortamı kur (PyTorch CUDA 13.0 sürümüyle gelir; başka CUDA için requirements.txt'deki torch satırını değiştir)
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 3) Eğitilmiş modelleri indir (GitHub Release "modeller-v1"; her paketin SHA-256 özeti kontrol edilir)
python app/modelleri_indir.py sifirdan

# 4) Arayüzü aç
streamlit run app/studio.py
```

Tarayıcıda `http://localhost:8501` açılır. `sifirdan` paketi yalnızca **Sıfırdan model (Transformer)** yolunu açar.
Diğer yollar için ilgili paketi indir:

| Yol (arayüzdeki ad) | Paket | Boyut | Ek gereksinim |
|---|---|---|---|
| Sıfırdan model (Transformer) | `sifirdan` | ~320 MB | yok |
| Sembolik temsil hizalama (MIDI-REPA) | `hizalama` | ~430 MB | ACE-Step ortamı (aşağıda) |
| Kaskad: besteci → sentezleyici | `kaskad` | ~850 MB | ACE-Step ortamı |
| Hazır model, LoRA ince ayarlı | `lora` | ~65 MB | ACE-Step ortamı ve ACE-Step 1.5 turbo ağırlıkları |
| Hazır model, ince ayarsız | – | – | ACE-Step ortamı ve ACE-Step 1.5 turbo ağırlıkları |

Hepsini birden indirmek için: `python app/modelleri_indir.py hepsi`.

**ACE-Step ortamı ve ağırlıkları.** Hizalama, kaskad ve hazır model, ACE-Step 1.5'in VAE'sini ya da kendisini
kullanır ve ayrı bir Python ortamında çalışır (PyTorch ve diffusers sürümleri ana ortamdan ayrı tutuldu). Arayüz bu
ortamı `tools/acestep_env` altında arar (şu an Windows yolu: `tools/acestep_env/Scripts/python.exe`).

Bizim kullandığımız hazır model **ACE-Step 1.5 turbo (`acestep-v15-turbo`)**. Ağırlıkları Hugging Face'te tek bir depoda:
<https://huggingface.co/ACE-Step/Ace-Step1.5> (içindeki `acestep-v15-turbo` klasörü modelin kendisi, `vae` klasörü
hizalama ve kaskad için gereken ses kodlayıcı). Kod: <https://github.com/ACE-Step/ACE-Step-1.5>.

```bash
git clone https://github.com/ACE-Step/ACE-Step-1.5.git tools/ACE-Step-1.5
cd tools/ACE-Step-1.5

# uv'yi kur (https://docs.astral.sh/uv/), sonra ortamı tools/acestep_env altına kur:
#   Windows PowerShell:  $env:UV_PROJECT_ENVIRONMENT = "../acestep_env"; uv sync
#   Linux / macOS:       UV_PROJECT_ENVIRONMENT=../acestep_env uv sync
uv sync

# Ağırlıkları tools/ACE-Step-1.5/checkpoints/ altına indirir
uv run acestep-download --download-source huggingface
```

Dikkat: ACE-Step'in **xl-turbo** (`acestep-v15-xl-turbo`) gibi daha büyük sürümleri ayrı modellerdir. Bu reponun LoRA
adaptörü yalnızca `acestep-v15-turbo` ile çalışır, başka sürümle çalışmaz. ACE-Step'in ağırlıkları ve lisansı bu
reponun parçası değildir; burada yalnızca bizim eğittiğimiz LoRA adaptörü paylaşılır. ACE ortamının bu adımlarla sıfırdan
kurulumu temiz bir bilgisayarda denenmedi.

### Kullanım

1. Sol menüdeki **Yol** listesinden bir sistem seç. Beş seçenek var:
   Sıfırdan model, Hazır model (LoRA ince ayarlı), Hazır model (ince ayarsız), Sembolik temsil hizalama, Kaskad.
2. **Üret** sekmesinde müzik türünü (ve süreyi) seç, **BESTELE** düğmesine bas. Modellerin ayarları dinleme testlerindeki
   ayarlarla sabittir; her üretimde başlangıç sayısı (seed) otomatik seçilir ve parçanın kartında yazar.
3. Hazır model sayfasındaki **⇄ karşılaştır** düğmesi, LoRA'lı ve ince ayarsız modeli aynı tür ve aynı seed ile üretip
   A / B olarak karışık verir; hangisinin hangisi olduğunu "Cevabı göster" ile sonradan açarsın (kör dinleme).
4. Üretilen parçalar **Galeri** sekmesinde dinlenip WAV olarak indirilebilir.

Komut satırından üretmek için: `python src/generate/generate_track.py --tags genre:jazz --seconds 60 --name deneme`
(yalnızca sıfırdan sistem).

**Notlar:**

- Hizalama, kaskad ve hazır model arka planda bir GPU işçisiyle (`app/gpu_isci.py`) çalışır; modeller ilk üretimde
  yüklenir, sonrakiler beklemeden başlar. ACE-Step büyük olduğu için ona geçince diğerleri GPU'dan boşaltılır.
- Arka plandaki ağaç `app/agac.svg` dosyasından gelir; yeniden çizmek için `python app/agac_uret.py`.
- Model paketlerini kendin üretmek istersen (kendi eğittiğin ağırlıklarla): `python app/model_paketle.py`. Eğitim
  checkpoint'lerinden yalnızca üretimde gereken kısmı alır, `paket/` klasörüne zip yazar.

## Repo yapısı

```
app/            Streamlit arayüzü (studio.py), GPU işçisi ve hazır model / kaskad üretim betikleri
configs/        Veri, VQ-VAE, Transformer, flow-matching modeli, Vocos ve örnekleme ayarları (YAML)
data/manifests/ Parça listeleri, bölmeler, ön işleme ve dinleme raporları
docs/           Deney günlüğü, makale taslakları ve literatür notları
experiments/    Her deney kendi klasöründe: config, kodun o anki kopyası, eğriler, metrikler,
                ön kayıt dosyaları ve dinleme sonuçları
  acik_ortuk_karsilastirma/  Makaledeki son karşılaştırma (kaskad ve hizalama)
  iki_asamali_zincir/        Sentezleyici (aşama 1) ve besteci (aşama 2)
  revizyon_analizleri/       Ek analizler: besteci, hatalı notalar, ikinci transkripsiyon modeli, anlamlılık
models/         Dondurulmuş en iyi sıfırdan model: README, SHA-256 özetleri ve çözülmüş config
src/            Veri hazırlama, modeller, eğitim, üretim ve değerlendirme kodu
```

## Kurulum ve kullanım

Python 3.12 ve CUDA'lı bir NVIDIA GPU gerekir.

```bash
pip install -r requirements.txt
```

`requirements.txt` PyTorch'u CUDA 13.0 sürümüyle kurar; başka bir CUDA sürümünde PyTorch satırını kendi sisteminize
göre değiştirin. ACE-Step 1.5 VAE'sini kullanan kısımlar ayrı bir ortamda çalışır: kod `tools/ACE-Step-1.5`,
Python ortamı `tools/acestep_env`. Arayüzün nasıl açılacağı yukarıdaki [Arayüz](#arayüz) bölümünde.

**Veri hazırlama**

```bash
python src/data/build_manifest.py
python src/data/preprocess.py --config configs/data.yaml
python src/data/split_dataset.py --config configs/data.yaml
```

**Sıfırdan sistemin eğitimi:** Her bileşen kendi config'iyle eğitilir; `--set` ile tek tek ayarların üzerine
yazılabilir.

```bash
python src/train/train_vqvae.py       --config configs/vqvae.yaml       --run-name vqvae_rvq4_x4_main
python src/data/export_tokens.py      --checkpoint experiments/vqvae_rvq4_x4_main/checkpoints/best.pt
python src/train/train_transformer.py --config configs/transformer.yaml --run-name transformer_style10
python src/train/train_renderer.py    --config configs/renderer.yaml    --run-name renderer_flow_main
python src/train/train_vocos.py       --config configs/vocos.yaml       --run-name vocos_main
python src/generate/generate_track.py --tags genre:jazz --seconds 60 --name deneme
```

**Son karşılaştırmanın deneyleri:** Her deneyin klasöründe kendi kodu ve çalıştırma betiği var
(`experiments/acik_ortuk_karsilastirma/kod/calistir.ps1`, `experiments/iki_asamali_zincir/`). Deneylerin tabloları ve
kararları [docs/makale_deneyler.md](docs/makale_deneyler.md) dosyasında.

## Veri ve model ağırlıkları

- **Veri:** MTG-Jamendo (ana kaynak), bir lo-fi koleksiyonu ve tek tek dinlenerek onaylanmış Free Music Archive
  parçaları; yalnızca vokalsiz parçalar. Ses dosyaları repoda yok; hangi parçaların kullanıldığı `data/manifests/`
  altında.
- **Ağırlıklar:** Arayüzün kullandığı eğitilmiş modeller (sıfırdan sistem, hizalanmış DiT, sentezleyici, besteci ve
  ACE-Step LoRA adaptörü) GitHub Release `modeller-v1` altında, dört zip olarak (toplam yaklaşık 1,7 GB). Eğitim
  checkpoint'leri (optimizer dahil, ~3 GB) boyutları nedeniyle repoda yok. En iyi sıfırdan modelin bileşenleri ve SHA-256
  özetleri [models/sifirdan_en_iyi_2026-11-19/](models/sifirdan_en_iyi_2026-11-19/) altında.
- **Ses örnekleri:** Dinleme testindeki 150 kesit makalenin ek materyali olarak ayrıca paylaşılır.
