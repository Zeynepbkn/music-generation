# Düşük Kaynakla Sıfırdan Müzik Üretimi

Stil koşullu, sakin enstrümantal müzik üreten bir sistem. Sistem, önceden eğitilmiş hiçbir bileşen kullanılmadan, tek bir tüketici GPU'sunda (RTX 5060 Ti, 16 GB) sıfırdan eğitildi. Proje, aynı problemi farklı yollarla deneyen bir dizi ön kayıtlı deneyle birlikte geliyor: sıfırdan zincir, hazır ses kodlayıcı üstünde kendi üreticimiz ve hazır modelin LoRA ile ince ayarı.

Bu repo bir araştırma kod tabanıdır. Hedef iyi müzik üreten bir ürün değil, **düşük kaynaklı sıfırdan eğitimin sınırlarını kontrollü deneylerle belgelemektir.**

## Sistem

Tamamen sıfırdan eğitilen zincir dört parçadan oluşur (toplam ~89 M parametre):

```
stil etiketi ──► Transformer ──► RVQ token'ları ──► Renderer ──► mel ──► Vocos ──► ses
                 (43,1 M)                            (14,9 M)            (13,6 M)
                                     ▲
       mel ──► VQ-VAE kodlayıcı ─────┘  (eğitim için token çıkarımı, 17,7 M)
```

| Bileşen | Ne yapar | Ayrıntı |
|---|---|---|
| **VQ-VAE** | Mel spektrogramı ayrık token'lara çevirir | 4 seviyeli artık vektör nicemleme (RVQ), zamanda 4× sıkıştırma, seviye başına 1.024 kod, 21,5 kare/sn |
| **Transformer** | Stil etiketinden token dizisi üretir | Yalnızca çözücü, 12 katman, 512 boyut; MusicGen gecikme düzeni; sınıflandırıcısız yönlendirme (CFG 3); ~47,6 sn bağlam |
| **Renderer** | Token'lardan mel spektrogram kurar | Flow matching ile eğitilmiş U-Net; VQ-VAE çözücüsünün boğuk sesini düzeltir |
| **Vocos** | Mel'i sese çevirir | Sıfırdan eğitildi; kör dinlemede Griffin-Lim'den açıkça iyi |

## Veri

- **Kaynaklar:** MTG-Jamendo (ana kaynak), bir lofi koleksiyonu ve tek tek dinlenerek onaylanmış Free Music Archive parçaları.
- **Boyut:** 10 stilde (ambient, chillout, classical, easy listening, electronic, jazz, lofi, new age, soundtrack, diğer) yalnızca sakin ve vokalsiz parçalar. Eğitim seti 3.001 parça, 202,6 saat.
- **Bölmeler:** Stil oranları korunarak ayrıldı ve sanatçı sızıntısı önlendi; bir sanatçının bütün parçaları tek bölümdedir. Doğrulama (299 parça) ve test (297 parça) bölümleri 5 Kasım 2026'da mühürlendi; sonradan eklenen veri yalnızca eğitime girer.
- **Ön işleme:** Mono, 22.050 Hz, −20 LUFS, 128 bantlı mel (n_fft 1.024, hop 256).
- **Ton kaydırma:** Eğitim parçalarının ±1 ve ±2 yarım ton kaydırılmış kopyaları veri çoğaltma için kullanıldı (Rubber Band).

Ses dosyaları ve mel önbelleği repoda yoktur. Hangi parçaların kullanıldığı `data/manifests/` altındaki listelerde.

## Sonuçlar

Bütün kör dinlemeler tek dinleyiciyle (projenin yazarı), 1–5 ölçeğinde ve ses yüksekliği eşitlenmiş, karışık sıralı kesitlerle yapıldı. Her deneyin karar kuralı eğitimden önce yazıldı ve SHA-256 özeti eğitim loguna kaydedildi.

| Sistem | Ses temsili | Melodi puanı (gerçek müzik ≈ 4,7–4,95) |
|---|---|---|
| Tamamen sıfırdan zincir (en iyi model) | Kendi VQ-VAE + renderer + Vocos | 1,65–2,15 |
| Hibrit v2: 120,7 M DiT + MIDI-REPA | Donmuş ACE-Step 1.5 VAE | 2,55–3,25 |
| İki aşamalı zincir: besteci → sesleştirici | Donmuş ACE-Step 1.5 VAE | 2,00 |
| Aşama 1 sesleştirici, gerçek parçanın notalarıyla (üst sınır) | Donmuş ACE-Step 1.5 VAE | 3,95 |
| ACE-Step 1.5, ince ayarsız (referans) | Hazır model | 3,45 |

Puanlar farklı dinleme oturumlarından gelir; aynı satırdaki aralık oturumlar arası farkı gösterir.

**Ana bulgular:**

1. **Darboğaz ses zinciri değil, üreticidir.** Gerçek token'lardan kurulan seste melodi korunuyor. Transformer'ın ürettiği token'lara geçildiğinde melodi puanı 2,5 puan düşüyor. Ses temsili güçlü bir hazır modelinkiyle değiştirildiğinde tını gerçeğe yaklaştı (KAD 162,9 → 28,6), ama melodi gelmedi.
2. **Validation kaybı kulağı izlemedi.** Birçok müdahale kaybı belirgin biçimde iyileştirdi ama kör dinlemede fark yaratmadı: iki aşamalı ince seviye modeli, kroma rehberi, seviye bırakma ve örnekleme taraması.
3. **Sistem veriyle sınırlı.** Verinin yarısıyla eğitimde validation kaybı 0,63 nat kötüleşti. Ton kaydırma kaybı 5,224'ten 4,792'ye indirdi; ancak kulakla doğrulanmış bir melodi kazancı iddia edilmez.

Ayrıntılı anlatı ve tablolar:

- [docs/makale_sifirdan_model.md](docs/makale_sifirdan_model.md): en iyi sıfırdan modelin hikâyesi
- [docs/makale_deneyler.md](docs/makale_deneyler.md): bütün deneylerin tabloları ve yeniden üretme komutları

## Repo yapısı

```
app/            Streamlit arayüzü (studio.py) ve ACE-Step / iki aşamalı zincir üretim betikleri
configs/        Veri, VQ-VAE, Transformer, renderer, Vocos ve örnekleme ayarları (YAML)
data/manifests/ Parça listeleri, bölmeler, ön işleme ve dinleme raporları
docs/           Makale taslakları, literatür notları, kalite sorunları ve eğitim planı
experiments/    Her deney kendi klasöründe: config, kodun o anki kopyası, eğriler, metrikler,
                ön kayıt dosyaları ve dinleme sonuçları
models/         Dondurulmuş en iyi sıfırdan model: README, SHA-256 özetleri ve çözülmüş config
results/        Koşu özetleri (CSV)
src/
  data/         İndirme, seçim, ön işleme, bölme, token çıkarımı, ton kaydırma, nota çıkarımı
  models/       VQ-VAE, Transformer, renderer, Vocos ve ince seviye modelleri
  train/        Eğitim betikleri ve Optuna boyut taraması
  generate/     Etiketten parça üretimi ve sese çevirme
  eval/         Tanı ölçümleri, kör dinleme setleri, dinleme sunucusu ve analizler
```

## Kurulum

Python 3.12 ve CUDA'lı bir NVIDIA GPU gerekir.

```bash
pip install -r requirements.txt
```

`requirements.txt` PyTorch'u CUDA 13.0 sürümüyle kurar; başka bir CUDA sürümünde PyTorch satırını kendi sisteminize göre değiştirin. Ton kaydırma için [Rubber Band](https://breakfastquay.com/rubberband/) komut satırı aracının `tools/` altında olması gerekir. ACE-Step 1.5 ile ilgili kısımlar ayrı bir ortam kullanır (`tools/ACE-Step-1.5`).

## Kullanım

Bütün komutlar proje kökünden çalıştırılır.

**Veri hazırlama**

```bash
python src/data/build_manifest.py
python src/data/preprocess.py --config configs/data.yaml
python src/data/split_dataset.py --config configs/data.yaml
```

**Eğitim:** Her bileşen kendi config'iyle eğitilir. `--set` ile tek tek ayarların üzerine yazılabilir.

```bash
python src/train/train_vqvae.py       --config configs/vqvae.yaml       --run-name vqvae_rvq4_x4_main
python src/data/export_tokens.py      --checkpoint experiments/vqvae_rvq4_x4_main/checkpoints/best.pt
python src/train/train_transformer.py --config configs/transformer.yaml --run-name transformer_style10
python src/train/train_renderer.py    --config configs/renderer.yaml    --run-name renderer_flow_main
python src/train/train_vocos.py       --config configs/vocos.yaml       --run-name vocos_main
```

**Üretim**

```bash
python src/generate/generate_track.py --tags genre:jazz --seconds 60 --name deneme
```

**Arayüz:** Stil seçip parça üretmek ve sistemleri yan yana dinlemek için:

```bash
streamlit run app/studio.py
```

## Model ağırlıkları

Checkpoint'ler (`*.pt`, `*.safetensors`) boyutları nedeniyle repoya dahil değildir. En iyi sıfırdan modelin bileşenleri ve SHA-256 özetleri [models/sifirdan_en_iyi_2026-11-19/](models/sifirdan_en_iyi_2026-11-19/) altında listelenmiştir.

## Sınırlılıklar

- Bütün kör dinlemeler tek dinleyiciyle yapıldı ve dinleyici projenin yazarıdır. Sonuçlar bağımsız dinleyicilerle tekrarlanmalıdır.
- Dinlemeler çoğunlukla 20 gruptan oluştu; bu boyut yalnızca büyük farkları gösterebilir.
- Eğitimler tek seed ile yapıldı.
- Bazı lofi parçalarının lisansı doğrulanmayı bekliyor.
