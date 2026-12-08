# Az Veriyle Müzik Üretiminde Melodi: Kaskad mı, Sembolik Temsil Hizalama mı?

Az veriyle (3.001 enstrümantal parça, 202,6 saat) ve tek bir tüketici GPU'suyla (RTX 5060 Ti, 16 GB) müzik
üreten modeller inandırıcı bir tını üretebiliyor, ama dinleyicinin takip edebileceği bir **melodi** üretemiyor. Bu
repo, bu sorunu çözmek için modele nota bilgisi vermenin iki yolunu eşit koşullarda karşılaştıran çalışmanın kodunu,
deneylerini ve makalesini içerir.

> **Kısa cevap:** Doğru notalar verilirse kaskad yolu açıkça daha iyi melodi üretir. Notaları da modelin yazması
> gerekiyorsa sembolik temsil hizalama daha iyidir; kaskad, bestecinin yazdığı zayıf notalar yüzünden geride kalır.

Makale: [makale/main.tex](makale/main.tex) (IEEE formatı, İngilizce). Bütün deneylerin ayrıntıları:
[docs/makale_deneyler.md](docs/makale_deneyler.md).

---

## Problem

Önce her şeyi sıfırdan eğittiğimiz bir sistem kurduk. Ürettiği müzikte tını vardı, melodi yoktu: kör dinleme testinde
melodi puanı 5 üzerinden **1,83**, gerçek müzik ise **4,77** aldı.

Literatürde bunun bilinen çaresi, modele **sembolik (nota) bilgi** vermek. Bunun iki yolu var:

```mermaid
flowchart LR
    subgraph K["Kaskad yolu (cascaded route)"]
        direction LR
        S1(["Stil"]) --> C["Besteci<br/>(composer)"]
        C -->|"piano roll"| SY["Nota koşullu sentezleyici<br/>(note-conditioned synthesizer)"]
        SY --> V1["Donmuş VAE<br/>çözücü"] --> A1(["Ses"])
    end
    subgraph H["Sembolik temsil hizalama (symbolic representation alignment)"]
        direction LR
        S2(["Stil"]) --> D["Hizalanmış model<br/>(aligned model)"]
        D --> V2["Donmuş VAE<br/>çözücü"] --> A2(["Ses"])
        R[/"Piano roll<br/>yalnızca eğitimde"/] -.->|"hizalama kaybı"| D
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
| **RQ1** | Gerçek notalar verildiğinde kaskad yolu daha iyi melodi verir mi? | Kaskad yolunun ulaşabileceği üst sınır: mükemmel bir besteciyle ne olurdu? |
| **RQ2** | Notaları da model yazmak zorunda olduğunda kaskad daha iyi melodi verir mi? | Kaskadın gerçek kullanımdaki hâli |

## Deney tasarımı

Bütün üreticiler aynı DiT omurgasını (diffusion transformer backbone, ~120M parametre) kullanır, aynı veriyle
rastgele başlangıçtan eğitilir ve sesleri aynı donmuş VAE (ACE-Step 1.5) çözer. Böylece sistemler arasındaki fark yalnızca
nota bilgisinin nasıl verildiğinden gelir.

```mermaid
flowchart LR
    DATA[("3.597 enstrümantal parça<br/>10 stil, sanatçıya göre bölünmüş")]
    DATA --> TR["Eğitim seti<br/>3.001 parça, 202,6 sa"]
    DATA --> VA["Doğrulama seti<br/>299 parça<br/>ön deneyler"]
    DATA --> TE[("Test seti<br/>297 parça<br/>son karşılaştırmaya kadar mühürlü")]
    PRE["Ön kayıt<br/>karar kuralları ve seed'ler<br/>eğitimden önce yazıldı"] -.-> GEN
    TR --> GEN["Hizalanmış model, sentezleyici, besteci<br/>aynı DiT omurgası, her biri 24 sa"]
    GEN --> LIS["Kör dinleme testi<br/>30 grup × 5 kesit<br/>melodi ve ses kalitesi, 1–5"]
    GEN --> OBJ["Nesnel ölçümler<br/>sistem başına 297 kesit"]
    TE --> LIS
    TE --> OBJ
    LIS --> DEC["Wilcoxon + Holm<br/>RQ1 ve RQ2'nin cevabı"]
    OBJ --> EXP["Melodi nerede kayboluyor?<br/>Ölçümler dinleyiciyle uyuşuyor mu?"]
    PRE -.-> DEC
```

- **Ön kayıt:** Karar kuralları, eşikler ve seed'ler eğitimden önce yazıldı; dosyanın SHA-256 özeti her eğitimin
  loguna kaydedildi. Sonradan yapılan her değişiklik tarih ve gerekçesiyle belgelendi.
- **Kör dinleme:** Her grupta beş kesit (gerçek, sentezleyici + gerçek notalar, kaskad, hizalanmış model, sıfırdan
  sistem) rastgele harflerle ve karışık sırayla, ses yüksekliği eşitlenerek dinlendi.
- **Nesnel ölçümler:** FAD-VGGish, FAD-CLAP, KAD, KL-PaSST, Audiobox Aesthetics, transkripsiyon F1 (note F1, frame F1),
  overlapped area (OA) ve ezberleme kontrolü. Kararlara girmezler; farkın nereden geldiğini gösterirler.

## Sonuçlar

Bütün sonuçlar mühürlü **test setinde** ölçüldü.

### Kör dinleme testi (1–5, 30 grup)

![Ortalama melodi ve ses kalitesi puanları](makale/figures/listening_scores.png)

| Sistem | Melodi | Ses kalitesi |
|---|---|---|
| Gerçek müzik | 4,77 | 4,80 |
| Sentezleyici + gerçek notalar | **4,17** | 3,57 |
| Hizalanmış model | **2,83** | 2,60 |
| Kaskad (besteci → sentezleyici) | 2,13 | 1,97 |
| Sıfırdan sistem | 1,83 | 1,67 |

### Ön kayıtlı kararlar

![Grup başına melodi farkları](makale/figures/paired_differences.png)

| Hipotez | Fark | Ortalama [%95 GA] | Holm p | Karar |
|---|---|---|---|---|
| **H1 (RQ1)** | Sentezleyici (gerçek notalar) − hizalanmış model | +1,33 [0,87, 1,77] | 0,0002 | Kaskad yolu daha iyi |
| **H2 (RQ2)** | Kaskad − hizalanmış model | −0,70 [−1,17, −0,17] | 0,017 | Hizalama daha iyi |

### Melodi nerede kayboluyor?

```mermaid
flowchart LR
    RN["Gerçek notalar"] --> S1["Sentezleyici"] --> R1["Melodi 4,17<br/>note F1 0,510"]
    CN["Bestecinin notaları"] --> S2["Aynı sentezleyici"] --> R2["Melodi 2,13<br/>note F1 0,466"]
    VAE["Gerçek ses → VAE → ses<br/>(VAE reconstruction)"] --> R3["note F1 0,507<br/>VAE'nin izin verdiği tavan"]
```

- Sentezleyici, verilen notaları VAE'nin izin verdiği doğrulukta çalıyor (note F1 0,510; VAE reconstruction 0,507).
- Bestecinin notalarını da neredeyse aynı doğrulukla çalıyor (0,466). Yani kaskadın kaybı büyük ölçüde
  **bestecinin yazdığı notalardan** geliyor; notalar ses modeli olmadan sade bir tonla çalındığında bile gerçek
  notaların çok gerisinde kaldı (2,40'a karşı 4,00).
- Dağılım ölçümleri (FAD, KAD, KL-PaSST) yalnızca stil etiketiyle üreten sistemleri dinleyiciyle aynı sıraladı, ama
  sentezleyiciyi hizalanmış modelin gerisine koydu. Melodi sorusuna cevabı yalnızca dinleme testi verdi.

## Bu çalışma nasıl ilerledi?

```mermaid
flowchart TD
    A["1. Tamamen sıfırdan sistem<br/>VQ-VAE + Transformer + flow matching + Vocos<br/>melodi 1,65–2,15"] --> B
    B["2. Ses kodlayıcıyı değiştir: hazır VAE + kendi DiT'imiz<br/>tını gerçeğe yaklaştı (KAD 162,9 → 28,6), melodi gelmedi<br/>→ darboğaz kodlayıcı değil, üretici"] --> C
    C["3. Nota bilgisi ver: iki yol<br/>kaskad ve sembolik temsil hizalama<br/>ön deneyler doğrulama setinde"] --> D
    D["4. Ön deneylerdeki sorunları düzelt<br/>nota rulosu gecikmesi, körleme, sayfa etkisi"] --> E
    E["5. Son karşılaştırma: mühürlü test seti<br/>RQ1: kaskad yolu üstün (+1,33)<br/>RQ2: hizalama üstün (−0,70)"]
    B -.-> F["Referans: hazır ACE-Step 1.5 + LoRA ince ayarı<br/>çok daha iyi müzik, ama başkasının<br/>ön eğitim verisiyle; LoRA kulakta kazanç getirmedi"]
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
- **Tek eğitim:** Her sistem 16 GB'lık tek bir GPU'da yaklaşık 24 saatte bir kez eğitildi; bu bütçeyle tohum tekrarı
  yapılamadı.
- **Tek besteci:** H2 bu besteci ve bu veri ölçeği için geçerli, kaskad yolunun geneli için değil.
- **Ölçek:** Eğitim verisi MIDI-REPA'nınkinin yaklaşık 1/15'i; 20 saniyelik kesitler uzun yapıyı ölçmüyor.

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
makale/         Makale (main.tex), şekiller, şekil üretim betiği ve kaynak doğrulama raporları
models/         Dondurulmuş en iyi sıfırdan model: README, SHA-256 özetleri ve çözülmüş config
src/            Veri hazırlama, modeller, eğitim, üretim ve değerlendirme kodu
```

## Kurulum ve kullanım

Python 3.12 ve CUDA'lı bir NVIDIA GPU gerekir.

```bash
pip install -r requirements.txt
```

`requirements.txt` PyTorch'u CUDA 13.0 sürümüyle kurar; başka bir CUDA sürümünde PyTorch satırını kendi sisteminize
göre değiştirin. ACE-Step 1.5 VAE'sini kullanan kısımlar ayrı bir ortamda çalışır (`tools/ACE-Step-1.5`).

```bash
# Arayüz: stil seçip parça üretmek ve sistemleri yan yana dinlemek
streamlit run app/studio.py

# Makale şekillerini deney dosyalarından yeniden üretmek
python -X utf8 makale/sekil_uret.py

# Overleaf'e yüklenecek zip'i oluşturmak
python makale/zip_olustur.py
```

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
- **Ağırlıklar:** Checkpoint'ler boyutları nedeniyle repoda yok. En iyi sıfırdan modelin bileşenleri ve SHA-256
  özetleri [models/sifirdan_en_iyi_2026-11-19/](models/sifirdan_en_iyi_2026-11-19/) altında.
- **Ses örnekleri:** Dinleme testindeki 150 kesit makalenin ek materyali olarak ayrıca paylaşılır.
