# Makale Taslağı – Deneyler ve Sonuçlar

Bu dosya makalenin "Deneysel Kurulum" ve "Sonuçlar" bölümlerinin taslağıdır. Her sayının hangi dosyadan geldiği bölüm sonlarında yazılı. Deney ilerledikçe güncellenir. **Bekliyor** ile işaretli kısımların sonuçları henüz yok.

Son güncelleme: 3 Kasım 2026.

## 1. Deneysel kurulum

### 1.1 Veri

| Bölüm | Parça | Süre | Sanatçı |
|---|---|---|---|
| Eğitim | 2.310 | 157,6 sa | 488 |
| Validation | 299 | 20,5 sa | 81 |
| Test | 297 | 19,6 sa | 100 |

| Stil | Eğitim | Validation | Test |
|---|---|---|---|
| ambient | 353 (27,9 sa) | 47 (4,0 sa) | 42 (3,6 sa) |
| chillout | 264 (18,6 sa) | 34 (2,3 sa) | 33 (2,3 sa) |
| classical | 251 (15,1 sa) | 31 (2,1 sa) | 32 (1,8 sa) |
| easylistening | 260 (16,3 sa) | 33 (2,1 sa) | 37 (2,1 sa) |
| electronic | 117 (8,5 sa) | 16 (1,1 sa) | 15 (1,0 sa) |
| jazz | 610 (43,4 sa) | 78 (5,1 sa) | 76 (5,8 sa) |
| lofi | 133 (6,9 sa) | 17 (0,8 sa) | 17 (0,7 sa) |
| newage | 85 (6,5 sa) | 11 (1,1 sa) | 14 (0,7 sa) |
| other | 97 (5,9 sa) | 14 (0,8 sa) | 12 (0,7 sa) |
| soundtrack | 140 (8,6 sa) | 18 (1,1 sa) | 19 (1,0 sa) |
| **Toplam** | **2.310 (157,6 sa)** | **299 (20,5 sa)** | **297 (19,6 sa)** |

- **Kaynak:** 2.739 parça MTG-Jamendo'dan, 167 lofi parçası ayrıca toplandı.
- **Parça süresi:** ortanca 216 sn, ortalama 245 sn.
- **Seçim kuralları:** MTG-Jamendo'dan stil başına en fazla 300 parça, sanatçı başına en fazla 12 parça, en az 60 sn. Enerjik ve vokalli parçalar etiketlerine göre dışlandı. Electronic, newage ve soundtrack stillerinde yalnızca sakin etiketli parçalar tutuldu. Toplanan 3.927 parçanın 2.906'sı kaldı. Elenenlerin dağılımı: 966 sakin etiketi olmadığı için, 43 dinlemede (38 uygun değil, 5 vokal), 8 yapay zekâ üretimi olduğu için, 4 diğer nedenlerle.
- **Stiller:** 10 stil (ambient, chillout, classical, easylistening, electronic, jazz, lofi, newage, other, soundtrack).
- **Ayrım:** Her bölümde stil oranları aynı tutuldu. Bir sanatçının parçaları yalnızca tek bir bölümde yer alıyor, böylece sanatçı sızıntısı yok.
- **Mühür (5 Kasım 2026):** Validation ve test setleri mühürlendi (`data/manifests/sealed/`). Sonradan eklenecek veri yalnızca eğitime girer ve stillere orantılı eklenir. Validation ve test sanatçılarının yeni parçaları eklenmez. Mel istatistikleri sabit kalır. Kurallara uymayan bir manifest ile eğitim ve değerlendirme kodu çalışmaz.
- **FMA eklemesi (7 Kasım 2026):** Free Music Archive'dan (`fma_full`) yalnızca kulakla "uygun" bulunan parçalar eğitime eklendi. Yukarıdaki tablo, ekleme öncesi veriyi ve şimdiye kadarki bütün deneylerde kullanılan eğitim setini gösteriyor.
  - **Seçim:** 2000 ve sonrası, en az 60 sn, stillerimize eşlenen FMA türleri, vokal türleri hariç. 1.531 parça indirildi.
  - **Eleme:** İki tur dinleme yapıldı, her turda stil başına 10 parça; dinleme kör değildi.
    - 1. tur: rastgele seçilen parçalar. 89 parçanın 35'i uygun bulundu (%39; Jamendo temizlik dinlemesinde %71).
    - 2. tur: mevcut eğitim verisine en benzer parçalar. 90 parçanın 32'si uygun bulundu (%36).
    - Yalnızca uygun bulunan 67 parça eklendi (5,2 saat). Yeni eğitim seti 2.377 parça, yaklaşık 160,9 saat.
  - **Otomatik seçim denendi ama kullanılmadı:** CLAP benzerliği dinleyici kararlarını güvenilir tahmin etmedi. Mevcut eğitim verisine benzerlik için AUC 0,74 çıktı. Ancak bu benzerlikle öne alınan 2. turda uygun oranı rastgele seçilen 1. turdan yüksek değil (%36 / %39).
  - Ayrıntılar: `experiments/veri_kontrolleri/fma_dinleme/`.
- **Jamendo nötr parçaları (7 Kasım 2026):** Sakin etiketi olmayan ama dışlanan etiketi de olmayan MTG-Jamendo parçalarından 100 tanesi dinlendi; stillere eşit dağıtıldı, her sanatçıdan 1.
  - 49'u uygun bulundu (%49). 13 parçada, vokal etiketi olmamasına rağmen vokal duyuldu.
  - **2. tur (8 Kasım 2026):** Daha önce dinlenmemiş 124 nötr parça dinlendi (seed 2). 68'i uygun bulundu (%55), 13'ünde vokal vardı. Uygun bulunanlar train'e eklendi (+4,0 saat). Train toplam 2.494 parça, 168,1 saat; Transformer deneylerinin ilk 2.310 parçasından +184 parça.
  - **3. tur (8 Kasım 2026):** 130 parça dinlendi (seed 3; stil dağılımı 2. turun uygun oranlarına göre ayarlandı). 74'ü uygun bulundu (%57) ve train'e eklendi (+4,4 saat). Train toplam 2.568 parça, 172,4 saat; Transformer deneylerinin ilk train setine göre +258 parça.
  - **4. tur (8 Kasım 2026):** 50 parça dinlendi; az verili stiller öne alındı (newage, soundtrack, classical, electronic). 30'u uygun bulundu (%60) ve train'e eklendi (+1,7 saat). Train toplam 2.598 parça; sessiz bölümler kırpıldıktan sonra 174,1 saat. Transformer deneylerinin ilk train setine göre +288 parça.
  - **Ethno turu (8 Kasım 2026):** `genre:ethno` etiketli ve bizim stillerimizden birini taşıyan 72 parça dinlendi (sanatçı başına en fazla 2). Amaç etnik enstrüman çeşitliliği; yeni stil açılmadı, parçalar etiketlerindeki stile eklendi. 37'si uygun bulundu (%51); vokal oranı %14 ile nötr turlardan yüksek. Train'e +2,4 saat eklendi; toplam 2.635 parça, kırpılmış 176,5 saat (Transformer deneylerinin ilk train setine göre +325 parça).
  - Uygun bulunan 49 parça eklendi (3,3 saat). Eğitim seti 2.426 parça oldu: FMA ve Jamendo'dan toplam 116 parça, 8,5 saat eklendi.
  - Ayrıntılar: `experiments/veri_kontrolleri/jamendo_notr_dinleme/`.
- **Ön işleme:** Tek kanal, 22.050 Hz, -20 LUFS. 128 bantlı mel spektrogram (n_fft 1.024, hop 256).
- **Ön eleme:** Veri seçiminde dinleme ile elemeler yapıldı (vokal içeren ve stile uymayan parçalar).

> **Doğrulanacak:** Lofi parçalarının 137'sinin lisansı manifest'te "unknown" görünüyor, 22'si yalnızca dosya adından CC0 kabul edilmiş. Yayın öncesinde lisanslar doğrulanmalı ya da bu parçalar çıkarılarak sonuçlar yeniden üretilmeli.

### 1.2 Sistem

Tüm modeller sıfırdan, önceden eğitilmiş bileşen kullanılmadan, tek bir RTX 5060 Ti (16 GB) üzerinde eğitildi.

1. **VQ-VAE (17,7 M parametre):** Mel'i 4 seviyeli Residual VQ ile token'a çevirir. Her seviyede 1.024 kod var. Zamanda ×4 sıkıştırma yapar, saniyede 21,5 token karesi ve 861 bit üretir.
2. **Transformer (43,2 M parametre):** 12 katmanlı, sadece decoder'dan oluşan bir model; boyut 512, 8 attention başı. RVQ seviyelerini MusicGen'in delay pattern'iyle sıralar. 141 etiket (tür, enstrüman, ruh hali) ve iki zaman koşulu (pencere başlangıcı, toplam süre) ön ek olarak verilir. Bağlam penceresi 1.024 sütun, yaklaşık 47,6 sn. Eğitimde etiketlerin %30'u tek tek, %15 ihtimalle tamamı düşürülür; örneklemede Classifier-Free Guidance kullanılır.
3. **Token'dan mel'e, karşılaştırılan iki sistem:**
   - VQ-VAE dekoderi.
   - Flow Matching renderer (14,9 M parametre, U-Net, 12 adımlı Heun örnekleyici).
4. **Vocoder:** Griffin-Lim, 64 iterasyon. İki sistemde de aynı.

### 1.3 Model ve eğitim ayrıntıları

Her şey PyTorch 2.11 (CUDA 13.0) ile, hazır bir eğitim kütüphanesi kullanılmadan yazıldı. Ortak ayarlar:
- AdamW optimizer.
- bf16 karışık hassasiyet.
- Isınmalı (warmup) öğrenme hızı.
- Gradyan kırpma 1,0.
- Erken durdurma.
- Stil ve sanatçı dengeli örnekleme (her ikisinde üs 0,5).

**VQ-VAE (`vqvae_rvq4_x4_main`): 17,66 M parametre**

| Bölüm | Katmanlar | Parametre |
|---|---|---|
| Encoder | Giriş evrişimi (128 → 256), 3 aşamada 6 residual blok (her blokta GroupNorm, GELU, iki 1B evrişim; ikinci blokta genişleme 3), 2 adım-2 sıkıştırma evrişimi (256 → 512 → 512), çıkış evrişimi (512 → 128). Toplam 16 evrişim katmanı. | 8,96 M |
| Residual VQ | 4 seviye × 1.024 kod × 128 boyut. EMA ile güncellenir (bozunma 0,99). Kullanılmayan kodlar yenilenir. Commitment β 0,25. | Parametre değil, tampon |
| Decoder | Encoder'ın aynası: 6 residual blok, 2 yukarı örnekleme + evrişim. Toplam 16 evrişim katmanı. | 8,70 M |

**Flow Matching renderer (`renderer_flow_main`): 14,87 M parametre**

| Bölüm | Katmanlar | Parametre |
|---|---|---|
| Token kodlayıcı | Dondurulmuş VQ-VAE kod kitaplarından 4 seviyenin toplamı. 1B evrişim ağı: gizli boyut 256, 2 + 2 residual blok, aralarında ×4 yukarı örnekleme. Sonuç, mel çözünürlüğünde 16 kanallı bir koşul haritası. | 2,40 M |
| U-Net aşağı yol | 4 çözünürlük (32 → 64 → 128 → 256 kanal), her birinde 2 FiLM residual blok (zamana göre koşullanır). Token koşulu her seviyede 1×1 evrişimle eklenir. Seviyeler arasında adım-2 evrişimle aşağı örnekleme. | 3,04 + 0,34 M |
| Orta blok | FiLM blok, 8 başlı self-attention, FiLM blok | 2,76 M |
| U-Net yukarı yol | 4 çözünürlük, her birinde atlamalı bağlantılı 2 FiLM blok. Seviyeler arasında yukarı örnekleme + evrişim. | 5,52 + 0,77 M |
| Zaman gömmesi, giriş ve çıkış | Çıkış evrişimi sıfırla başlatılır | 0,04 M |

Örnekleme 12 adımlı Heun ile yapılır; çıkarımda EMA ağırlıkları (0,999) kullanılır.

**Transformer (`transformer_main`): 43,19 M parametre**

| Bölüm | Katmanlar | Parametre |
|---|---|---|
| Token gömmeleri | 4 seviye × (1.024 kod + boşluk + başlangıç) × 512 | 2,10 M |
| Etiket gömmesi | 141 etiket + boş etiket × 512 | 0,07 M |
| Zaman koşulu | 2 × (16 Fourier özelliği → 512 → 512, GELU) | 0,56 M |
| Konum gömmesi | 1.024 × 512 | 0,52 M |
| **12 Transformer bloğu** | Pre-LayerNorm. Her blokta 8 başlı nedensel self-attention (512 boyut, ~1,05 M) ve ileri beslemeli ağ (512 → 2.048 → 512, GELU, ~2,1 M). Dropout 0,1. | 37,83 M |
| Çıkış | LayerNorm + doğrusal katman (512 → 4 × 1.024) | 2,10 M |

Ön ek 32 etiket yuvası ve 2 zaman token'ından oluşur. Bağlam 1.024 token sütunu, yaklaşık 47,6 sn.

**Eğitim koşuları** (hepsi aynı veri ve aynı split; süreler loglardan, duraklamalar hariç):

| Koşu | Parametre | Batch | Örnek uzunluğu | Öğrenme hızı | Adım | Süre | Veri üzerinden geçiş* |
|---|---|---|---|---|---|---|---|
| `vqvae_ema_short` | 22,4 M | 32 | 5,0 sn | 3e-4 | 8.000 | 0,26 sa | 2,3 |
| `vqvae_fsq_short` | 22,1 M | 32 | 5,0 sn | 3e-4 | 8.000 | 0,23 sa | 2,3 |
| `vqvae_main` | 22,4 M | 32 | 5,0 sn | 3e-4 | 50.000 (durduruldu) | 1,26 sa | 14,1 |
| `vqvae_rvq4_x8_short` | 22,4 M | 32 | 5,0 sn | 3e-4 | 8.000 | 0,70 sa | 2,3 |
| `vqvae_rvq4_x4_short` | 17,7 M | 32 | 5,0 sn | 3e-4 | 8.000 | 0,24 sa | 2,3 |
| `vqvae_rvq4_x4_delta_short` | 17,7 M | 32 | 5,0 sn | 3e-4 | 8.000 | 0,23 sa | 2,3 |
| **`vqvae_rvq4_x4_main`** | 17,7 M | 32 | 5,0 sn | 3e-4 | 150.000 | 3,06 sa | 42,4 |
| **`renderer_flow_main`** | 14,9 M | 16 | 5,0 sn | 2e-4 | 100.000 | 9,25 sa | 14,1 |
| **`transformer_main`** | 43,2 M | 16 | 47,6 sn | 3e-4 | 42.000 / 60.000 (erken durdu; en iyi 26.000) | 3,12 sa | 56,3 (en iyide 34,9) |

\* Görülen toplam ses süresinin (adım × batch × örnek uzunluğu) 157,6 saatlik eğitim setine oranı. Transformer'ın validation kaybı yaklaşık 16 geçişten (12.000. adım) sonra iyileşmedi.

Ana sistemin üç modeli toplam 75,7 M parametre ve yaklaşık 15,4 saatlik eğitim. Tüm koşular dahil yaklaşık 18,4 saat.

Kaynak: `experiments/<koşu>/config_resolved.yaml` ve `train.log`; parametre sayıları model tanımlarından sayıldı.

### 1.4 Değerlendirme protokolü

- Model seçimi ve bütün tanılar yalnızca validation setinde yapıldı. Test seti en sonda, temel ve iyileştirilmiş sistem için tek seferde kullanılacak.
- Seed 0. Aynı ayarlarla yeniden çalıştırılan tanılar birebir aynı sonucu verdi. Transformer üretim tanısında 120 satırın 120'si aynı çıktı.

**Ölçümler:**

| Ölçüm | Tanım |
|---|---|
| L1 (dB) | Yeniden üretilen mel ile gerçek mel arasındaki ortalama mutlak fark |
| Melodi | Gerçek ve üretilen chroma arasındaki korelasyon |
| Zamansal detay | Üretilen mel'in kareden kareye değişiminin gerçeğe oranı; 1 = gerçek kadar canlı |
| Kayıp / perplexity | Transformer'ın gerçek token'lar üzerindeki cross-entropy değeri (nat) |
| Etiket kazancı | Etiketsiz kayıp − kendi etiketleriyle kayıp |
| Etiket özgüllüğü | Başka stilden bir parçanın etiketleriyle kayıp − kendi etiketleriyle kayıp |
| Kod kullanımı, entropi | 30 sn'lik kesitte kullanılan kod oranı ve normalize entropi (seviye 0) |
| Tekrar | Ardışık aynı token oranı ve tekrarlanan 4'lü dizi oranı (seviye 0) |
| Stil yoklaması | Kesitin seviye 0 kod dağılımının, eğitim setindeki 10 stil profilinden hangisine en yakın olduğu (Jensen-Shannon) |

## 2. Token temsili (VQ-VAE)

| Koşu | Niceleyici | Bit/s | Adım | L1 (dB) | Melodi | Zamansal detay |
|---|---|---|---|---|---|---|
| `vqvae_ema_short` | EMA VQ | 108 | 8.000 | 5,09 | 0,31 | 0,37 |
| `vqvae_fsq_short` | FSQ | 107 | 8.000 | 5,19 | 0,28 | 0,37 |
| `vqvae_main` | EMA VQ | 108 | 50.000 | 4,70 | 0,55 | 0,36 |
| `vqvae_rvq4_x8_short` | RVQ 4, ×8 | 431 | 8.000 | 4,21 | 0,63 | 0,43 |
| `vqvae_rvq4_x4_short` | RVQ 4, ×4 | 861 | 8.000 | 3,79 | 0,71 | 0,49 |
| `vqvae_rvq4_x4_delta_short` | RVQ 4, ×4 + delta kaybı | 861 | 8.000 | 3,75 | 0,71 | 0,48 |
| **`vqvae_rvq4_x4_main`** | RVQ 4, ×4 | 861 | 150.000 | **3,00** | **0,83** | 0,47 |

- Bit hızını artırmak en büyük farkı yarattı. Tek kod kitabıyla uzun eğitim melodiyi 0,55'e kadar çıkarabildi; RVQ ×4 ise aynı adım sayısında 0,71'e ulaştı.
- Zamansal detay hiçbir VQ-VAE'de 0,49'u geçmedi. Dekoder hızlı değişimleri ortalayıp yumuşatıyor, bu yüzden ses boğuk duyuluyor.

Kaynak: `results/vqvae_run_summary.csv`, `experiments/<koşu>/diagnostics/`.

## 3. Token'dan mel'e: dekoder ve renderer

Aynı gerçek token'lar (299 validation parçası) iki sistemle mel'e çevrildi.

| Sistem | L1 (dB) | Melodi | Zamansal detay |
|---|---|---|---|
| VQ-VAE dekoderi | 3,22 ± 0,42 | 0,82 ± 0,09 | 0,45 ± 0,14 |
| Flow Matching renderer | 4,49 ± 0,76 | 0,75 ± 0,12 | 0,99 ± 0,03 |

- Renderer zamansal detayı gerçek seviyeye getirdi (0,45 → 0,99). Dinlemede renderer gerçek mel'e yakın bulundu, dekoder boğuk bulundu.
- Bedeli: melodi sadakati düştü (0,82 → 0,75; parçaların %95'inde). L1'in yükselmesi beklenen bir sonuç; üretken model ayrıntıyı birebir kopyalamaz, benzerini üretir.

Kaynak: `experiments/renderer_flow_main/diagnostics/metrics.json`, `tracks.csv`.

### 3.1 Vocoder: Griffin-Lim yerine Vocos (`vocos_main`)

**Gerekçe:** 27 gerçek train parçasıyla yapılan ses kalitesi dinlemesinde (tek dinleyici) her adım, bir öncekiyle karşılaştırıldı:
- Kaynak dosyalar 27 parçanın 27'sinde iyi bulundu.
- 22,05 kHz'e çevirmek 10 parçayı belirgin biçimde boğuklaştırdı.
- Mel + Griffin-Lim (64 iterasyon) adımı 16 parçayı 22 kHz hâline göre daha boğuk ya da bulanık yaptı.
- İki adımın etkilediği parçalar birbirinden bağımsızdı (Fisher p ≈ 1).

**Model:** Vocos (Siuzdak, 2023), sıfırdan eğitildi:
- ConvNeXt gövde: 8 katman, 512 boyut, 13,6 M parametre. Çıkış ISTFT başlığıyla alınıyor (n_fft 1024, hop 256).
- Ayırıcılar: çok periyotlu ve çok çözünürlüklü.
- Kayıplar: hinge GAN, feature matching ve log-mel L1 (ağırlık 45).
- Veri: train parçalarından parça başına 6 kesit, her biri 10 sn; eğitimde 0,74 sn'lik rastgele kırpmalar alındı.
- Eğitim: 200.000 adım, batch 16, yaklaşık 13 saat. En iyi checkpoint val mel L1'e göre seçildi.

**Sonuç (897 validation kesiti, gerçek mel girişi):**

| | Vocos | Griffin-Lim | Vocos daha iyi | p (Wilcoxon) |
|---|---|---|---|---|
| mel L1 (dB) | 1,303 | 1,345 | %42 | 0,11 |
| Log-STFT farkı | 0,685 | 0,737 | %72 | 2·10⁻⁶⁹ |

**Kör dinleme (40 kesit, her stilden 4, A/B sırası rastgele, LUFS eşitlenmiş):**
- Vocos 25 kesitte referansa daha yakın bulundu, 12 kesitte fark duyulmadı, 3 kesitte Griffin-Lim daha yakındı (binom p = 3·10⁻⁵).
- Bozukluk işaretlenen 7 kesitin hepsi Griffin-Lim'di.

**Parlaklık ölçümleri karara yardımcı olmadı:** Spektral merkez, roll-off ve ZCR, Griffin-Lim'de referansa daha yakın çıktı (sapma %2–4; Vocos'ta %6–14). Bu, Griffin-Lim'in bozukluğunun spektral eğimden değil fazdan geldiğini gösteriyor. Mel L1 de Griffin-Lim'i kayırıyor, çünkü Griffin-Lim doğrudan mel genliğine uyacak biçimde optimize ediliyor. Kulağı izleyen tek sayısal ölçüm log-STFT farkı oldu.

#### 3.1.1 Gerçek mel ile üretilmiş mel arasındaki uyumsuzluk ve ince ayar

**Sorun:** Vocos yalnızca gerçek ses kayıtlarından hesaplanan mel spektrogramlarla eğitildi. Üretim sırasında ise girdi renderer'ın ürettiği mel oluyor. Bu iki mel türü birbirinden farklı:
- Renderer'ın mel'i, token'lardan istatistiksel olarak kurulduğu için daha yumuşak.
- İnce zaman ve frekans ayrıntıları daha az.
- Gürültü yapısı da farklı.

Eğitimde görülen girdi dağılımıyla kullanımdaki girdi dağılımının bu şekilde farklı olması bilinen bir durumdur. Bu uyumsuzluk, vocoder'ın gerçek mel'de gösterdiği üstünlüğün üretimde azalmasına yol açabilir.

**Neden gerçek mel ile başlandı:** Vocoder'ları önce gerçek mel ile eğitmek standart yöntemdir.
- HiFi-GAN (Kong vd., 2020) ve Vocos (Siuzdak, 2023) böyle eğitilir.
- Temel öğrenme bu aşamada olur: mel'den dalga formu kurmak, fazı tahmin etmek ve yüksek frekansları geri getirmek.
- Gerçek mel ile ses arasındaki eşleşme kusursuzdur. Bu yüzden vocoder bu aşamada üst modellerin hatalarından etkilenmeden öğrenir.
- Ayrıca vocoder token modellerinden bağımsız kalır. Böylece aynı vocoder VQ-VAE dekoderine, renderer'a ve ileride yeniden eğitilecek her Transformer'a takılabilir, ve sistemler arasındaki karşılaştırma adil olur.

**Ölçüm (eğitimden önce):** İnce ayara gerek olup olmadığı önce ölçüldü.
- 299 validation parçasının her birinin ortasından token sınırına hizalı 10 sn'lik bir kesit alındı.
- Bu kesitlerin gerçek VQ-VAE token'larından renderer ile mel üretildi.
- Bu mel'ler hem Vocos'tan hem Griffin-Lim'den geçirildi ve aynı kesitin gerçek sesiyle karşılaştırıldı.
- Token'lar gerçek parçadan geldiği için çıktı ile hedef eşleşmiş durumda. Bu sayede fark sayısal olarak ölçülebiliyor.
- Ölçüm: log-STFT farkı, gerçek mel değerlendirmesinde kulağı izleyen tek ölçüm. Buna ek olarak kör A/B dinlemesi (`src/eval/vocoder_on_renderer.py`).

**İnce ayar yöntemi (gerekirse):** HiFi-GAN makalesindeki yöntem izleniyor. Orada vocoder gerçek mel ile eğitilmiş, sonra konuşma sentezleyicinin (Tacotron 2) ürettiği mel'lerle ince ayar yapılmıştı. Bizde:
- **Girdi:** Train parçalarının gerçek token'larından renderer'ın ürettiği mel.
- **Hedef:** Aynı parçanın gerçek sesi.
- **Başlangıç:** `vocos_main` ağırlıkları. Eğitim sıfırdan yapılmıyor; kısa sürüyor ve düşük öğrenme hızıyla yapılıyor.

Bu kurulumla vocoder, yumuşak mel'den net ses kurmayı öğrenir. Gerçek mel'de öğrendiği temel yetenek ise korunur. İnce ayar sonrasında aynı ölçüm ve dinleme tekrarlanır.

**Sonuç (8 Kasım 2026; 299 validation kesiti, 10 sn):** Renderer mel'i, gerçek mel'den ortalama 4,25 dB uzakta.

| Girdi | Vocos log-STFT | Griffin-Lim log-STFT | Vocos daha iyi | p (Wilcoxon) |
|---|---|---|---|---|
| Gerçek mel | 0,666 | 0,742 | %89 | 6·10⁻⁴⁵ |
| Renderer mel | 0,858 | 0,923 | **%98** | 2·10⁻⁵⁰ |

- Mel L1'de iki girdi türünde de anlamlı bir fark yok (p = 0,08 ve 0,95).
- Uyumsuzluk Vocos'un üstünlüğünü ortadan kaldırmadı. Log-STFT farkındaki avantaj gerçek mel'de 0,076, renderer mel'inde 0,065; avantajın %86'sı korundu.
- Renderer mel'inde Vocos kesitlerin %98'inde daha iyi.
- **Kör dinleme (renderer mel'i; tek dinleyici, 20 kesit, her stilden 2, A/B sırası rastgele):**
  - Vocos 18 kesitte referansa daha yakın bulundu, 2 kesitte fark duyulmadı. Griffin-Lim hiçbir kesitte tercih edilmedi (binom p = 8·10⁻⁶).
  - Yeni bozukluk işaretlenen 14 sesin 13'ü Griffin-Lim'di, 1'i Vocos'tu.
  - Gerçek mel testinde sonuç 25 / 12 / 3'tü; renderer mel'inde fark daha da belirgin çıktı.
- **Karar: İnce ayar yapılmadı.** Gerçek mel ile eğitilen Vocos, üretilen mel'lerde de Griffin-Lim'den açıkça daha iyi. Uyumsuzluk ölçüldü ve pratikte bir sorun olmadığı görüldü.

## 4. Transformer

### 4.1 Eğitim

| Adım | Eğitim kaybı | Validation kaybı | Perplexity |
|---|---|---|---|
| 12.000 | 5,05 | 5,467 | 237 |
| 26.000 (seçilen) | 4,40 | **5,419** | 226 |
| 42.000 (erken durdurma) | 3,95 | 5,465 | 236 |

Eğitim kayıpları 1.000 adımlık ortalamalardır. Validation kaybı 12.000. adımdan sonra 5,42–5,48 aralığında kaldı. Eğitim 8 doğrulamada iyileşme olmayınca 42.000. adımda (planlanan 60.000'den önce) durdu. Eğitim ve validation kaybı arasındaki fark büyüyor; model eğitim verisini ezberlemeye başlıyor.

Kaynak: `experiments/transformer_main/curves/train_curves.csv`, `val_curves.csv`.

### 4.2 Öğretmen zorlamalı değerlendirme

Her validation parçasının başından, ortasından ve sonundan birer pencere alındı (299 parça × 3 pencere). Ölçülen kayıp (5,420), eğitimde kaydedilen en iyi validation kaybıyla (5,419) tutarlı.

| Koşul | Kayıp |
|---|---|
| Kendi etiketleri | 5,420 ± 0,511 |
| Etiketsiz | 5,446 ± 0,519 |
| Başka stilden bir parçanın etiketleri | 5,415 ± 0,513 |

- **Etiket kazancı** 0,027 ± 0,059 nat (yaklaşık %0,5). **Etiket özgüllüğü** -0,005 ± 0,081, sıfırdan ayırt edilemiyor. 299 parçanın 138'inde yanlış stilin etiketleri daha düşük kayıp verdi. **Model etiketlerdeki stil bilgisini kullanmıyor.**
- Doğruluk %7,0, ilk 5 tahmin içinde doğru %19,1.
- **RVQ seviyelerinin kaybı:** 4,52 / 5,44 / 5,70 / 6,01. Rastgele tahmin ln 1024 = 6,93 olduğuna göre, ince ayrıntı seviyeleri neredeyse tahmin edilemiyor.
- **Pencere konumuna göre kayıp:** baş 5,31, orta 5,54, son 5,41.

| Stil | Kayıp | Etiket kazancı | Etiket özgüllüğü | Doğruluk |
|---|---|---|---|---|
| electronic | 5,109 | 0,006 | -0,015 | 0,085 |
| chillout | 5,229 | 0,023 | -0,038 | 0,085 |
| newage | 5,229 | 0,006 | -0,038 | 0,075 |
| ambient | 5,306 | 0,024 | 0,006 | 0,075 |
| jazz | 5,469 | 0,044 | 0,033 | 0,065 |
| classical | 5,492 | 0,016 | -0,035 | 0,072 |
| easylistening | 5,504 | 0,029 | 0,005 | 0,070 |
| lofi | 5,505 | 0,063 | -0,011 | 0,065 |
| soundtrack | 5,557 | -0,003 | -0,026 | 0,060 |
| other | 5,851 | -0,003 | -0,065 | 0,042 |

Kaynak: `experiments/transformer_main/diagnostics/metrics.json`, `tracks.csv`.

### 4.3 Üretim

Her stilden 4 validation parçası seçildi; toplam 40 parça. Her biri için üç kesit hazırlandı:
- **Etiketli üretim:** Transformer'a parçanın etiketleri verildi. CFG 3, sıcaklık 1,0, top-k 250, 30 sn.
- **Etiketsiz üretim:** Etiket yok, CFG yok.
- **Referans:** Gerçek parçanın ortasından aynı uzunlukta token kesiti.

| 40 kesit | Gerçek | Etiketli üretim | Etiketsiz üretim |
|---|---|---|---|
| Kod kullanımı | 0,307 | 0,198 | 0,194 |
| Normalize entropi | 0,790 | 0,654 | 0,648 |
| Ardışık aynı token | 0,008 | 0,054 | 0,070 |
| Tekrarlanan 4'lü dizi | 0,002 | 0,045 | 0,052 |
| Stil yoklaması doğruluğu (şans 0,10) | 0,375 | 0,175 | 0,075 |

- Üretilen kesitler gerçeğe göre yaklaşık %35 daha az kod kullanıyor. Kısa döngüleri 7–20 kat daha sık tekrarlıyor.
- İstenen stilden bağımsız olarak üretimlerin 33/40'ı jazz ya da lofi profiline en yakın çıktı; bu oran etiketli ve etiketsiz üretimde aynı. Jazz, eğitim setinin %26'sını oluşturuyor.
- Etiketli ve etiketsiz üretimin stil doğruluğu arasındaki fark (7'ye karşı 3 doğru) 40 örnekte anlamlı değil.
- Stil yoklaması gerçek kesitlerde bile 0,375'te kalıyor. Yani yalnızca büyük farkları gösterebilen kaba bir ölçüm.

Kaynak: `experiments/transformer_main/diagnostics/sampling/cfg3_temp1_topk250/metrics.json`, `generated.csv`.

### 4.4 Örnekleme ayarları (`transformer_style10`)

- **Ne:** Yeniden eğitim yapmadan, tekrarın ve melodi kaybının ne kadarının örneklemeden geldiğini ölçmek.
- **Model:** Tarama `transformer_main` yerine `transformer_style10` üzerinde yapıldı, çünkü sonraki denemelerin tabanı bu model (§4.7).
- **Izgara:** 24 ayar:
  - CFG {1; 1,5; 3; 5}; CFG 1 = etiket var, yönlendirme yok
  - sıcaklık {1,0; 1,1; 1,2}
  - top-k {250; kapalı}

  Her ayar §4.3'teki 40 prompt ile ölçüldü. Ses ölçümleri her prompt'ta alındı ve taban ayara (CFG 3, sıcaklık 1, top-k 250) karşı eşleştirilmiş Wilcoxon testiyle karşılaştırıldı.
- **Hipotez:** Daha yüksek sıcaklık ve daha düşük CFG tekrarı azaltır. Ama stil yoklamasını düşürebilir, müzikal tutarlılığı da bozabilir.

| Ayar (etiketli, 40 prompt) | Stil | Kod kullanımı l0 | 4'lü tekrar | Nota değişimi | Ton netliği | Sessiz kare |
|---|---|---|---|---|---|---|
| CFG 3, T 1, top-k 250 (taban) | 0,40 | 0,259 | 0,025 | 0,195 | 0,172 | 0,059 |
| CFG 3, T 1, top-k kapalı | 0,38 | 0,355 | 0,002 | 0,240 | 0,173 | 0,009 |
| CFG 5, T 1, top-k kapalı | 0,45 | 0,333 | 0,003 | 0,231 | 0,178 | 0,009 |
| CFG 5, T 1,1, top-k kapalı | 0,50 | 0,382 | 0,000 | 0,252 | 0,163 | 0,005 |
| CFG 1,5, T 1,2, top-k kapalı | 0,20 | 0,427 | 0,000 | 0,265 | 0,154 | 0,002 |
| CFG 1, T 1, top-k 250 | 0,18 | 0,247 | 0,008 | 0,183 | 0,182 | 0,043 |
| *Gerçek token'lar* | *0,38* | *0,307* | *0,002* | *0,251* | *0,196* | *0,004* |

- **En büyük etkiyi top-k'yı kapatmak yaratıyor.** 12 ayarın hepsinde nota değişimi tabandan yüksek (0,231–0,265; hepsinde p < 0,001). Sessizlik 0,002–0,015'e iniyor, 4'lü tekrar neredeyse sıfıra düşüyor. Top-k 250 açıkken sıcaklığı artırmanın etkisi daha küçük (0,193–0,219).
- **Ton netliği hiçbir ayarda anlamlı biçimde değişmiyor** (0,152–0,198; en küçük p = 0,09).
- **Kod kullanımı gerçeği aşıyor.** Top-k kapalı ve sıcaklık 1,1–1,2 olduğunda kod kullanımı gerçeğin (0,307) belirgin biçimde üstüne çıkıyor (0,38–0,43). Nota değişimindeki artışın bir kısmı rastgelelikten gelebilir.
- **Stil için CFG 3–5 gerekli.** CFG 1–1,5'te stil yoklaması 0,10–0,25; CFG 5'te 0,43–0,50.
- **Kulakla karşılaştırma** (`experiments/ornekleme_dinleme_transformer_style10/`): Sıcaklık 1'deki iki top-k kapalı ayar (CFG 3 ve CFG 5) tabanla kör dinlemede karşılaştırıldı. Daha önce dinlenmemiş 20 parça × 3 ayar = 60 kesit kullanıldı; karar ölçütü dinlemeden önce yazıldı.

  | Ayar (20 parça) | Melodi | Davul | Uğultu |
  |---|---|---|---|
  | CFG 3, top-k 250 (taban) | 1,50 | 4,00 | 4,75 |
  | CFG 3, top-k kapalı | 1,75 (p = 0,096) | 3,85 | 4,65 |
  | CFG 5, top-k kapalı | 1,95 (p = 0,133) | 3,35 | 4,40 |

  - Hiçbir aday melodide tabandan anlamlı biçimde iyi değil (Bonferroni sonrası eşik p < 0,025). Taban ayar kaldı.
  - Farkların yönü adaylardan yana; uğultu artmadı.
  - 60 kesitin 54'ünde uğultu 4–5.
  - Örnekleme ayarı, ölçümde nota değişimini gerçek seviyeye yaklaştırıyor, ama kulakla duyulan sorunu çözmüyor. Sorun modelin ürettiği token'larda.

Kaynak: `experiments/transformer_style10/diagnostics/kesit4/sampling_sweep.csv`, `sampling_sweep.yaml`, `sampling/<ayar>/`.

### 4.5 Kör dinleme testi

**Set:** 4.3'teki her stilden birer parça, üç koşulda 30 kesit:
- 10 gerçek token kesiti,
- 10 etiketli üretim,
- 10 etiketsiz üretim.

Hepsi aynı renderer ve Griffin-Lim'den geçti. Ses seviyesi farkı ipucu olmasın diye hepsi tepe sınırına takılmayan ortak bir seviyeye (-26,97 LUFS) getirildi. Dosyalar anonim adlarla (`parca_01` … `parca_30`) ve karışık sırayla sunuluyor.

**Her kesit için dinleyiciden istenenler:**
- Kaynak: gerçek parça mı, model üretimi mi?
- Stil: 10 stilden biri ya da "emin değilim".
- Müzikalite: 1–5.
- Kısa bir döngüyü tekrarlıyor mu?

**Analiz:**
- Gerçek ile üretileni ayırt etme doğruluğu (0,5 = ayırt edilemiyor).
- Koşul başına stil doğruluğu. Şansa (0,10) karşı tek taraflı binom testi uygulanır.
- Ortalama müzikalite ve "tekrarlıyor" oranı.

**Ön kayıtlı beklenti (dinlemeden önce, ölçümlerden):** Üretimler gerçekten daha düşük müzikalite ve daha yüksek tekrar alır. Etiketli ve etiketsiz üretim arasında stil farkı duyulmaz.

**Sonuçlar (1 dinleyici, yazar; 30/30 kesit, 3 Kasım 2026):**

| | Gerçek | Etiketli üretim | Etiketsiz üretim |
|---|---|---|---|
| "Gerçek parça" denme oranı | 0,80 | 0,10 | 0,00 |
| Müzikalite (1–5) | 4,40 ± 1,26 | 2,00 ± 1,25 | 1,60 ± 0,70 |
| Stil doğruluğu (şans 0,10) | 0,20 | 0,10 | 0,00 |
| "Emin değilim" cevabı | 0/10 | 5/10 | 6/10 |
| "Kısa döngü tekrarı" işareti | 0,10 | 0,00 | 0,10 |
| Sessiz kare oranı | 0,000 | 0,003 | 0,075 |

**Gerçek ile üretileni ayırt etme:**
- Dinleyici 30 kesitin 27'sinde doğru tahmin etti (0,90; şansa karşı tek taraflı binom p = 4 × 10⁻⁶).
- 3 hata vardı:
  - İki gerçek kesit (ambient, jazz) üretim sanıldı. Ambient kesit müzikalitede 1 aldı.
  - Bir etiketli üretim (easylistening) gerçek sanıldı ve 4 aldı.

**Müzikalite:**
- Gerçek kesitler 4,4, üretimler 1,6–2,0 aldı.
- Etiketli ile etiketsiz üretim arasındaki fark (2,0'a karşı 1,6) küçük. Aynı stildeki çiftler karşılaştırıldığında 10 stilin 5'inde fark yok, 3'ünde etiketli, 2'sinde etiketsiz daha yüksek.

**Stil tanıma:**
- Dinleyici gerçek kesitlerde bile stili 10'da 2 doğru bildi. Sakin stiller (ambient, newage, easylistening, chillout) kulakla da birbirine karışıyor.
- Bu yüzden insan stil tanıması bu stil kümesinde etiketlerin etkisini ölçmek için yeterince hassas değil.
- Üretimlerde dinleyici çoğunlukla hiçbir stil seçemedi (20 üretimin 11'inde "emin değilim").

**Ölçümle çelişen bulgu: kısa döngü tekrarı duyulmadı.**
- Token ölçümü üretimlerde 7–20 kat fazla tekrar gösteriyordu (4.3). Ama dinleyici 20 üretimin yalnızca 1'inde döngü işaretledi.
- Notlarda bunun yerine şunlar anlatılıyor:
  - uğultu,
  - "yağmur çiselemesi gibi" gürültü,
  - yalnızca davul benzeri vuruşlar,
  - uzun sessizlikler,
  - "ahenk yok, karmaşık".
- Üç etiketsiz kesitte sürenin %19–27'si sessiz geçiyor; bunların ikisinde dinleyici "hiç ses gelmiyor" diye not düştü.

**Açıklayıcı analiz (20 üretim, Spearman):**

| Müzikalite ile | ρ | p |
|---|---|---|
| Sessiz kare oranı | -0,50 | 0,026 |
| Kod kullanımı (seviye 0) | 0,52 | 0,018 |
| Ardışık aynı token | -0,27 | 0,24 |

Bu analiz önceden planlanmamıştı ve 3 karşılaştırma içeriyor. Bonferroni düzeltmesinden sonra (eşik 0,017) hiçbiri anlamlı değil, yalnızca hipotez üretir. Ardışık token tekrarı kod kullanımıyla güçlü ve ters ilişkili (ρ = -0,72, p < 10⁻¹³; 4.3'teki 80 üretim; `generated.csv`).

**Olası yorum:** Ardışık aynı token muhtemelen kısa bir melodik döngüye değil, durağan bir sese karşılık geliyor: uğultu, sessizlik ya da sabit gürültü. Bu yüzden 4.3'teki "tekrar" ölçümü "döngü" diye değil, "durağanlık" diye okunmalı. Dinleyicinin müzikaliteyle ilişkilendirdiği şey kod çeşitliliği ve sessizlik.

Kaynak: `experiments/transformer_main/listening/transformer_main_cfg3_temp1_topk250_seed0/` (`raw_ratings_zeynep.csv` ham cevaplar, `ratings_zeynep.csv` anahtarla birleştirilmiş parça başına sonuçlar, `summary_zeynep.json` özet).

**Dosyalar:**
- Sayfa: `experiments/transformer_main/listening/transformer_main_cfg3_temp1_topk250_seed0/sayfa/index.html`.
- Cevap anahtarı ve sonuçlar: `experiments/transformer_main/listening/transformer_main_cfg3_temp1_topk250_seed0/`.
- Analiz: `python src/eval/review_blind_listening.py --ratings <indirilen csv> --key-dir experiments/transformer_main/listening/transformer_main_cfg3_temp1_topk250_seed0 --listener <ad>`.

### 4.6 Melodi zincirin hangi adımında kayboluyor? (harmonik/vurmalı ölçümü)

Kör dinlemede üretimler için "uğultu", "yalnızca davul gibi sesler" ve "melodi duyulmuyor" notları vardı. Kaybın yerini bulmak için 10 validation parçasının (her stilden 1) aynı 30 saniyesi beş sürümde ölçüldü:
- Orijinal ses
- Mel + Griffin-Lim
- Gerçek token'lar + renderer
- Etiketli üretim
- Etiketsiz üretim

Her kesit HPSS ile harmonik ve vurmalı kısımlara ayrıldı. Ölçümler:
- **Ton netliği:** Harmonik kısmın chroma dağılımında 1 − normalize entropi.
- **Nota değişimi:** Harmonik kısmın 0,5 saniyelik bloklardaki normalize chroma dağılımı arasındaki ortalama toplam değişim uzaklığı. 0 = hep aynı nota sınıfları.

Aynı 50 kesit karışık sırayla, kaynakları gizlenerek dinlendi. Her kesite üç ölçekte 1–5 puan verildi: melodi duyulurluğu, davul baskınlığı, uğultu.

| 10 parça (ortalama) | Harmonik oran | Ton netliği | Nota değişimi | Spektral düzlük | Sessiz kare | Melodi (kulak) | Davul (kulak) | Uğultu (kulak) |
|---|---|---|---|---|---|---|---|---|
| Orijinal (22 kHz) | 0,836 | 0,203 | 0,243 | 0,008 | 0 | 4,9 | 1,0 | 1,2 |
| Mel + Griffin-Lim | 0,821 | 0,201 | 0,244 | 0,010 | 0 | 4,5 | 1,2 | 1,3 |
| Gerçek token'lar + renderer | 0,806 | 0,200 | 0,246 | 0,009 | 0 | 4,2 | 1,0 | 1,9 |
| Etiketli üretim | 0,910 | 0,138 | 0,150 | 0,007 | 0,003 | 1,7 | 1,9 | 4,1 |
| Etiketsiz üretim | 0,887 | 0,098 | 0,137 | 0,022 | 0,075 | 1,5 | 1,9 | 3,8 |

- **Ses zinciri melodiyi koruyor.** Ölçümlerde ton netliği 0,203 → 0,200, nota değişimi 0,243 → 0,246. Dinleme puanlarında zincirin hiçbir adımı anlamlı bir fark yaratmıyor; en büyüğü orijinal → mel + Griffin-Lim, melodi −0,4, p = 0,13. Mel + Griffin-Lim adımında harmonik oran az ama anlamlı biçimde düşüyor (−0,015; eşleştirilmiş Wilcoxon p = 0,002).
- **Melodi Transformer adımında kayboluyor.** Gerçek token'lardan etiketli üretime geçişte:
  - nota değişimi −0,096 (p = 0,014)
  - melodi puanı −2,5 (p = 0,002)
  - uğultu puanı +2,2 (p = 0,016)

  Etiketli ve etiketsiz üretim arasında ne ölçümde ne puanda anlamlı fark var.
- **Vuruşlar melodiyi bastırmıyor.** Üretimde vurmalı enerjinin payı gerçeğe göre daha az. Davul puanındaki artış (+0,9) anlamlı değil (p = 0,13). 20 üretimin yalnızca 3'ünde davul puanı 4; 15'inde uğultu 4–5.
- **Hangi ölçüm kulağı izliyor:** Grup içi Spearman ilişkileri:

  | Ölçüm ~ puan | Gerçek kesitler içinde (n = 30) | Üretimler içinde (n = 20) |
  |---|---|---|
  | Nota değişimi ~ melodi | +0,39 (p = 0,03) | +0,49 (p = 0,03) |
  | Ton netliği ~ melodi | +0,36 (p = 0,05) | +0,46 (p = 0,04) |
  | Sessiz kare ~ melodi | — | −0,62 (p = 0,003) |
  | Harmonik oran ~ melodi | 0,00 | +0,12 |
  | Spektral düzlük ~ uğultu | +0,22 | +0,12 |

  Harmonik oran ve spektral düzlük algıyı izlemiyor. Ton netliği, tek bir nota sınıfında asılı kalan uğultuya yüksek değer verebiliyor; nota değişimi bu durumda düşük kalıyor.
- **Yorum:** Üretilen ses enerji bakımından sürekli, ama nota sınıfları zaman içinde ilerlemiyor. Algılanan bozukluk vuruş baskınlığı değil; durağan bir uğultu ve araya giren sessizlik.
- **Sınırlılıklar:**
  - Tek dinleyici (yazar) ve 10 parça.
  - Nota değişimi puanlar görüldükten sonra tanımlandı (tek parametre, ayarlanmadı); bağımsız bir kesit setinde doğrulanmalı.
  - HPSS ayrıştırmasının doğruluğu kulakla kontrol edilmedi.

Kaynak: `experiments/harmonik_vurmali_olcum_transformer_main/`
- `olcumler/kesitler.csv`: kesit başına ölçümler
- `olcumler/ozet.json`: ölçüm ortalamaları ve eşleştirilmiş testler
- `dinleme/ratings_zeynep.csv`: puanlar
- `dinleme/ozet_zeynep.json`: puan ortalamaları, testler ve ilişkiler

### 4.7 Yalnızca stil koşulu (`transformer_style10`)

Soru: `transformer_main`'in 141 gürültülü etiketi yerine yalnızca parçanın 10 ana stilinden biri koşul olarak verilirse model koşulu takip ediyor mu? Mimari, veri, bölmeler, seed ve eğitim ayarları aynı tutuldu. Yalnızca koşul değişti:
- her parçaya tek etiket, `genre:<stil>`
- etiket düşürme yok
- pencerelerin %15'i tamamen koşulsuz

Ölçümler doğrulama setinden; üretim ayarları CFG 3, sıcaklık 1, top-k 250.

| Ölçüm | Ne anlatıyor | `transformer_main` (141 etiket) | `transformer_style10` (10 stil) | Gerçek token'lar |
|---|---|---|---|---|
| En iyi adım | | 26.000 | 44.000 | |
| Doğrulama kaybı ↓ | Gerçek parçanın token'larını ne kadar iyi tahmin ediyor | 5,420 | **5,383** | |
| `cond_gain` ↑ | Koşul verilince kayıp ne kadar düşüyor | 0,027 | **0,040** | |
| `tag_specificity` ↑ | Yanlış stil verilince kayıp ne kadar artıyor | −0,005 (p = 0,75) | 0,006 (p = 0,42) | |
| Stil yoklaması, etiketli ↑ | Üretim, istenen stilin token profiline mi benziyor (şans 0,10) | 0,175 (7/40) | **0,400 (16/40)** | 0,375 |
| Stil yoklaması, etiketsiz | Etiketsiz üretimde aynı ölçüm | 0,075 | 0,025 | |
| Kod kullanımı l0, etiketli ↑ | Kod kitabının ne kadarı kullanılıyor (çeşitlilik) | 0,198 | **0,259** | 0,307 |
| Entropi l0, etiketli ↑ | Kodlar ne kadar dengeli kullanılıyor | 0,654 | **0,732** | 0,790 |
| Tekrar l0, etiketli ↓ | Bir karenin bir öncekiyle aynı olma oranı | 0,054 | **0,044** | 0,008 |
| 4'lü tekrar l0, etiketli ↓ | Aynı 4 token'lık kalıbın yinelenmesi | 0,045 | **0,025** | 0,002 |
| **Nota değişimi, etiketli** ↑ | Notalar zaman içinde ilerliyor mu (melodiyi en iyi izleyen ölçüm) | 0,150 | **0,216** | 0,246 |
| Nota değişimi, etiketsiz ↑ | | 0,137 | **0,185** | |
| Ton netliği, etiketli ↑ | Belirgin notalar var mı | 0,138 | 0,170 | 0,199 |
| Ton netliği, etiketsiz ↑ | | 0,098 | 0,160 | |
| Sessiz kare, etiketli ↓ | Kesitin ne kadarı sessiz | **0,003** | 0,084 | 0 |
| Sessiz kare, etiketsiz ↓ | | 0,075 | 0,065 | |

- **Stil koşulu üretimi yönlendiriyor.** Etiketli üretimin stil yoklaması 0,175'ten 0,400'e çıktı. Bu, gerçek token'ların değeriyle (0,375) aynı düzeyde. Aynı 40 istemde 10 istem yalnızca yeni modelde doğru çıktı, 1 istem yalnızca eskisinde (McNemar p = 0,012). Şans düzeyinin çok üstünde (binom p < 10⁻⁶). Üretim artık jazz/lofi'ye çökmüyor: tahmin edilen stiller jazz 10, chillout 9, lofi 8, other 5, classical 4.
- **Öğretmen zorlamalı ölçümde etiket özgüllüğü hâlâ sıfırdan ayırt edilemiyor** (0,006, Wilcoxon p = 0,42; 299 parçanın 160'ında pozitif). Gerçek bir önceki bağlam verildiğinde model sonraki token'ı büyük ölçüde o bağlamdan tahmin ediyor, stil koşulu kaybı çok az değiştiriyor. Koşulun etkisi asıl olarak sıfırdan üretimde, CFG ile görünüyor.
- **Melodi:** Etiketli üretimde nota değişimi 0,150'den 0,216'ya çıktı. Aynı 10 parçanın 9'unda yeni model daha yüksek (Wilcoxon p = 0,014); gerçek token'lara (0,246) yaklaşıyor. Etiketsiz üretimde de artış var (0,137 → 0,185, p = 0,049). Ton netliği de artıyor (0,138 → 0,170), ama bu artış anlamlı değil (p = 0,38).
- **Çeşitlilik ve tekrar:** Kod kullanımı ve entropi gerçeğe yaklaştı; 4'lü kalıp tekrarı yarıya indi.
- **Kötüleşen tek ölçüm sessizlik.** Etiketli üretimde sessiz kare oranı 0,003'ten 0,084'e çıktı; 10 parçanın hepsinde artış var (p = 0,004). Artışın çoğu iki kesitten geliyor: soundtrack (%43 sessiz) ve newage (%26). Gerçek token'larda sessizlik yok. B9'da sessizlik melodi puanını düşürüyordu.
- **Dikkat:** Nota değişimi yalnızca sesli bloklarda hesaplanıyor. Çok sessiz bir kesitte bu sayı az sayıda bloğa dayanır. Yeni modelin artışı bu yüzden kulakla da doğrulanmalı.
- **40 prompt ile yeniden ölçüm.** Bu tablodaki ses ölçümleri stil başına tek kesite dayanıyordu. Bu yüzden iki model stil başına 4 kesitle, aynı 40 prompt üzerinde yeniden ölçüldü (eşleştirilmiş Wilcoxon):

  | Etiketli üretim, 40 prompt | `transformer_main` | `transformer_style10` | p | Gerçek token'lar |
  |---|---|---|---|---|
  | Nota değişimi | 0,151 | 0,195 | 0,001 | 0,251 |
  | Ton netliği | 0,125 | 0,172 | 0,011 | 0,196 |
  | Sessiz kare | 0,021 | 0,059 | 0,020 | 0,004 |

  - Melodi ölçümlerindeki artış, ilk tanıda ölçülen 10 parça çıkarıldığında da sürüyor: kalan 30 prompt'ta nota değişimi +0,038 (p = 0,017), ton netliği +0,052 (p = 0,023). Artış ilk tanının gösterdiğinden (+0,066) küçük.
  - Sessizlik artışı bu 30 prompt'ta anlamlı değil (p = 0,26).
  - Kulakla 10 yeni parçada fark duyulmadı (§4.8).

  Kaynak: `experiments/<model>/diagnostics/kesit4/` ve `results/transformer_audio_kesit4_main_vs_style10.json`.

Kaynak:
- `experiments/transformer_style10/diagnostics/`
- `results/transformer_run_summary.csv`
- iki modelin `sampling/cfg3_temp1_topk250/audio.csv` dosyaları

### 4.8 Nota değişiminin yeni kesitlerde doğrulanması

Nota değişimi §4.6'da puanlar görüldükten sonra tanımlanmıştı. Bu yüzden bağımsız bir sette sınandı. Kurulum:
- **Parçalar:** Tanıların hiçbirinde kullanılmamış 10 validation parçası, her stilden 1.
- **Koşullar:** Gerçek token'lar, `transformer_main` etiketli, `transformer_style10` etiketli ve `transformer_style10` etiketsiz; toplam 40 kesit, 30'ar saniye.
- **Ölçüm ve dinleme:** §4.6'daki ölçüm ayarları ve aynı üç soru (1–5); kör ve karışık sırada.
- **Başarı ölçütü:** Dinlemeden önce yazıldı: üretilen 30 kesitte nota değişimi ~ melodi için ρ > 0 ve p < 0,05.

| Koşul (10 kesit) | Nota değişimi | Ton netliği | Sessiz kare | Melodi | Davul | Uğultu |
|---|---|---|---|---|---|---|
| Gerçek token'lar | 0,215 | 0,175 | 0,003 | 3,8 | 1,7 | 2,4 |
| `transformer_main` etiketli | 0,182 | 0,147 | 0,096 | 1,6 | 3,1 | 3,8 |
| `transformer_style10` etiketli | 0,183 | 0,140 | 0,090 | 1,7 | 3,3 | 3,7 |
| `transformer_style10` etiketsiz | 0,197 | 0,197 | 0,032 | 2,1 | 2,2 | 3,8 |

- **Ölçüt sağlandı.** Üretilen 30 kesitte nota değişimi ~ melodi ilişkisi ρ = +0,54 (p = 0,002). Sessizliği %10'u aşan kesitler çıkarıldığında +0,64 (n = 23).
- **Ton netliği de melodiyi izliyor** (+0,66, p < 0,001). Bu analiz önceden planlanmamıştı.
  - İki ölçü birbirine sıkı bağlı (ρ = 0,65).
  - Ton netliği sabit tutulduğunda nota değişiminin ek katkısı kalmıyor: kısmi ρ = +0,13 (p = 0,48).
  - Tersi geçerli değil: nota değişimi sabit tutulduğunda ton netliğinin katkısı sürüyor, kısmi ρ = +0,48 (p = 0,007).
  - Melodi için iki ölçü birlikte raporlanıyor.
- **Bu 10 parçada iki model arasında fark yok.** Melodi puanı 1,6 / 1,7 (p = 0,78), nota değişimi 0,182 / 0,183. 40 prompt'ta ölçülen nota değişimi farkı (+0,04, §4.7) bu 10 parçada görünmüyor; 10 parçalık bir set, bu büyüklükteki bir farkı güvenilir biçimde göstermeye yetmiyor.
- **Melodi açığı sürüyor.** Gerçek token'lara göre melodi puanı −2,2 (p = 0,010).
- **Davul bu sette daha belirgin.** Üretimlerde 3,1–3,3, gerçek token'larda 1,7 (fark +1,4, p = 0,08). Harmonik oran davul puanını izliyor (üretimlerde ρ = −0,56). §4.6'da davul puanları neredeyse hep 1 olduğu için bu ilişki orada sınanamamıştı.
- **Sınırlılıklar:** Tek dinleyici (yazar), stil başına 1 parça. Ölçüt dışındaki analizler keşif amaçlı; çoklu karşılaştırma düzeltmesi yapılmadı.

Kaynak: `experiments/nota_degisimi_dogrulama_transformer_style10/`

### 4.9 Öğrenme eğrisi: eğitim verisinin yarısı

`transformer_style10`, eğitim verisinin yarısıyla yeniden eğitildi. Her stilden seed 0 ile yarısı seçildi: 1.153 parça, 77,6 saat. Model, ayarlar ve mühürlü validation seti aynı. Karar ölçütü eğitimden önce yazıldı: validation kaybı ≥ 0,03 nat kötüyse ya da 40 prompt'ta nota değişimi veya ton netliği ≥ 0,02 düşükse (p < 0,05) "veri önemli".

| | Tam veri | Yarım veri |
|---|---|---|
| En iyi validation kaybı | 5,381 (44.000. adım) | 6,008 (18.000. adım) |
| Son eğitim kaybı | 4,08 | 3,87 |
| Etiketli nota değişimi / ton netliği | 0,195 / 0,172 | 0,202 / 0,203 (p = 0,69 / 0,11) |

- **Veri önemli.** Validation kaybı farkı 0,63 nat, eşiğin 20 katı. Yarım veride ezberleme daha erken ve daha güçlü.
- **Ses ölçümleri farkı göstermiyor.** Nota değişimi ve ton netliği kötüleşmedi. Kayıp ile bu ölçümler arasındaki zayıf bağ §4.7'de de görülmüştü.
- **Sonuç:** Ç9 (dropout 0,2) başlatılmadı; önce eğitim verisi büyütülecek. Kayıp genellikle verinin kuvvet yasasıyla düştüğü için, 2 kat veriden beklenen kazanç 0,63 nattan küçük olabilir.

Kaynak: `experiments/transformer_style10_yari_veri/`, `results/transformer_audio_kesit4_style10_vs_yari_veri.json`

### 4.10 Melodiyi RVQ'nun kaba seviyesi mi taşıyor? (eğitimsiz test)

**Amaç:** Kabadan inceye bir Transformer kurmaya değip değmeyeceğini, eğitim yapmadan test etmek.

**Kurulum:**
- 40 validation parçasının ortasından 30 sn'lik kesitler, üç hâlde:
  - gerçek token'lar;
  - **kaba gerçek:** 0. seviye gerçek, 1–3. seviyeleri `transformer_style10` üretti; 0. seviye üretim sırasında zorla gerçek değerde tutuldu;
  - tamamen üretilen.
- Hepsi renderer ve Vocos'tan geçti.
- Kör dinleme: 20 grup, her stilden 2, harfler rastgele. Her kesite 1–5 arası melodi puanı verildi.

**Sonuç:**
- Melodi puanları: gerçek 3,60; kaba gerçek 2,75; üretilen 1,75.
- Kaba gerçek, üretilenden 1,0 puan yüksek (p = 0,008). Gerçeğin ise 0,85 puan altında (p = 0,008).
- Yani üretimdeki melodi kaybının yaklaşık yarısı (%54) 0. seviyenin üretilmesinden geliyor. Geri kalanı, ince seviyelerin kaba seviyeyle uyumsuz üretilmesinden.
- Önceden yazılan karar kuralına göre sonuç **kısmi**.
- Nota değişimi ve ton netliği bu kurulumda melodi puanını izlemedi (ρ = 0,09 ve 0,12).

**Karar:** İki aşamalı bir model kurulacak. İlk aşama yalnızca 0. seviyeyi üreten bir Transformer. İkinci aşama, kaba seviyenin tamamını görerek ince seviyeleri dolduran çift yönlü bir model.

### 4.11 2. aşama: 0. seviyenin tamamını gören ince seviye modeli

**Amaç:** 0. seviye gerçekken ince seviyeler üretilince kaybolan melodiyi (4.10'daki 0,85 puan) geri kazanmak. Hipotez: eski model 0. seviyenin yalnızca geçmişini gördüğü için melodinin nereye gittiğini bilmiyor.

**Ön kayıt:** Karar kuralı eğitimden önce yazıldı; SHA-256 özeti iki eğitimin log'unda da duruyor (`experiments/asama2_ince_seviye_modeli/on_kayit_karar_kurali.md`). Kural: yeni − eski ≥ +0,5 ve p < 0,05 → başarılı; ≤ −0,5 ve p < 0,05 → daha kötü; aksi → fark gösterilemedi.

**Birinci tasarım (bırakıldı):** Çift yönlü maskeli doldurma (MaskGIT/SoundStorm tarzı). Ön kayıtlı ara kontrolü geçemedi (10.000. adımda 1. seviye 6,697, eşik 6,5) ve kurala uyularak durduruldu. Teşhis: ince seviye bilgisi büyük ölçüde parça içi tekrarlardan kopyalanarak tahmin ediliyor; maskeli model bunu soldan sağa modelden çok daha yavaş öğreniyor.

**İkinci tasarım:** 0. seviye üzerinde çift yönlü kodlayıcı (4 katman), 1–3. seviyeler için soldan sağa çözücü (8 katman); 42,0 M parametre (eski model 43,1 M). Optimizer, batch, pencere ve örnekleme (CFG 3, sıcaklık 1, top-k 250) eski modelle aynı. Eğitim 2.635 parçalık train setinde (eski model 2.310).

**Öğretmen zorlamalı validation (nat):** 1. seviye 5,42 → 5,03; 2. seviye 5,67 → 5,39; 3. seviye 5,97 → 5,70.

**Kör dinleme (40 grup, tek dinleyici, 1–5 melodi puanı):**

| | Gerçek | Eski | Yeni |
|---|---|---|---|
| Ortalama | 3,58 | 2,45 | 2,40 |

- Yeni − eski: −0,05 (13 grupta yüksek, 10 eşit, 17 düşük; Wilcoxon p = 0,83).
- İki model de gerçeğin ~1,1–1,2 puan altında (p < 0,0001).
- Destek ölçümleri: nota değişimi yenide daha düşük (0,219 / eski 0,241 / gerçek 0,258; p = 3·10⁻⁷), ton netliği farksız (p = 0,06), log-STFT uzaklığı çok az iyi (0,703 / 0,713).

**Karar (ön kayıtlı kurala göre):** Fark gösterilemedi. 1. aşamaya geçilmedi. Validation kaybındaki 0,3–0,4 nat'lık iyileşme kulakta melodiye dönüşmedi; dolayısıyla "ince seviyeler 0. seviyenin geleceğini bilmediği için melodi kayboluyor" hipotezi desteklenmedi. Eski model (2,45) 4.10'daki kaba gerçek puanına (2,75) yakın çıktı; kayıp başka parçalarda da tekrarlandı.

Kaynak: `experiments/asama2_nedensel_ince_seviye_modeli/` (`dinleme/sonuc.json`, `olcumler/ozet.json`), `experiments/asama2_ince_seviye_modeli/`

### 4.12 Melodi hangi RVQ seviyesinde kayboluyor? (seviye merdiveni, eğitimsiz test)

**Amaç:** 0. seviye gerçekken oluşan ~1,1 puanlık melodi kaybının hangi ince seviyeden geldiğini bulmak; ince seviyelerin token olarak üretilmesinin gerekli olup olmadığını sınamak.

**Kurulum:** Önceki testlerde kullanılmayan 20 validation parçası (stil başına 2), 30 sn. Beş hâl: G (0–3 gerçek), C (0–2 gerçek, 3 üretilmiş), B (0–1 gerçek), A (yalnız 0 gerçek), E (renderer'a yalnız 0. seviye verildi). Üreten model `transformer_style10`, CFG 3, sıcaklık 1, top-k 250. Karar kuralı ön kayıtlı (sha256 `2c45dd94…`).

**Sonuç (kör dinleme, 1–5 melodi puanı):**

| G | C | B | A | E |
|---|---|---|---|---|
| 3,35 | 3,60 | 3,10 | 2,15 | 1,45 |

- 1. seviyenin gerçek olması +0,95 (p = 0,003), 2. seviyenin gerçek olması +0,50 (p = 0,008) kazandırıyor. 3. seviye etkisiz (−0,25, p = 0,16).
- E, A'dan 0,70 düşük (p = 0,008); renderer yalnız 0. seviyeyle eğitilmediği için bu, ön kayıt gereği hüküm sayılmıyor.
- Nota değişimi ve ton netliği puan sırasını izledi.

**Yorum:** Melodiyi 0, 1 ve 2. seviyeler birlikte taşıyor. 4.11'deki başarısızlık bununla uyumlu: 1–2. seviyelerin doğru üretilmesi gerekiyor ve iki model de bunları ~5,0–5,4 nat kayıpla tahmin ediyor. Token olarak üretilmesi gerekmeyen tek seviye 3. seviye.

Kaynak: `experiments/seviye_merdiveni_testi_transformer_style10/`

### 4.13 Melodiyi tek RVQ seviyesinde toplamak (seviye bırakma + kroma hedefi)

**Amaç:** 4.12'ye göre melodi 0–2. seviyelere yayılıyor. Melodiyi 0. seviyede toplayan bir VQ-VAE eğitilirse yalnız bir seviyenin üretilmesi yeterli olabilir.

**Kurulum:** İki değişiklik: (D1) seviye bırakma: her örnek 0,5 olasılıkla yalnız ilk k seviyeyle (k, 1–4 arası eşit olasılıkla) kurulur; (D2) 0. seviyenin nicemlenmiş vektöründen kroma tahmin eden küçük bir baş, kayıp 1 − kosinüs, ağırlık 1. Kısa VQ-VAE'ler (8.000 adım, 2.635 parça): taban, D1, D1 + D2. Ön kayıtlar: Adım 1 sha256 `75bbf432…`, Adım 1b sha256 `c38b7be0…`.

**Sonuç, ölçüm (kroma korelasyonu, yalnız 0 / 0–1 / 0–2 / 0–3. seviye):** taban 0,483 / 0,639 / 0,688 / 0,704; D1 0,494 / 0,612 / 0,645 / 0,657; D1 + D2 0,714 / 0,779 / 0,796 / 0,802. Ölçüme göre D1 + D2 seçildi.

**Sonuç, kulak (1–5 melodi puanı, tek dinleyici):**

| Test | Ses kurucu | Gerçek | Taban, tüm seviyeler | Taban, yalnız 0 | Aday, yalnız 0 | Aday − taban (yalnız 0) |
|---|---|---|---|---|---|---|
| Adım 1 (9 grup) | VQ-VAE çözücüsü | 4,44 | 2,00 | 1,11 | 1,22 | +0,11 (p = 1,0) |
| Adım 1b (18 grup) | Kısa renderer (10.000 adım, flow matching) | 4,00 | 2,83 | 2,11 | 2,06 | −0,06 (p = 0,76) |

Adım 1b'de geçerlilik koşulu sağlandı: tüm seviyeleri gören renderer, yalnız 0. seviyeyi görenden +0,72 yüksek (p = 0,010).

**Yorum:** Kroma hedefi ölçümü büyük ölçüde yükseltti ama iki farklı ses kurucuyla da kulakta fark yaratmadı. Ölçüm, modele doğrudan kroma hedefi verildiğinde melodi ölçüsü olarak geçersizleşiyor (hedefe uyum, duyulan ezgi değil). Ön kayıtlı kurala göre tam eğitim başlatılmadı ve bu tasarım kapandı. Sınır: D1 ile D2'nin ayrı etkisi ayrılmadı; kısa eğitim.

Kaynak: `experiments/sifirdan_adim1_kisa_vqvae_denemeleri/`, `experiments/sifirdan_adim1b_kisa_renderer_denemeleri/`

### 4.14 İnce seviyelerde düşük örnekleme sıcaklığı (eğitimsiz test)

**Amaç:** Melodi 1–2. seviyeler üretilirken kayboluyor (4.12). Bu seviyeleri daha düşük sıcaklıkla örneklemek melodiyi korur mu? (MusicLM'nin ince aşamada daha düşük sıcaklık kullandığı ikincil bir kaynakta geçiyor; doğrulanmadı.)

**Kurulum:** `transformer_style10`, tam üretim, 20 sn, CFG 3, top-k 250, 0. seviye sıcaklık 1; 1–3. seviyeler 1,0 / 0,8 / 0,6 / 0,4, aynı seed. 20 validation etiketi (stil başına 2). Ön kayıt sha256 `a5780ac9…`; üç aday 1,0 ile karşılaştırıldı, Holm düzeltmesi.

**Sonuç (kör dinleme, 1–5 melodi puanı):** gerçek 4,20; 1,0 → 1,20; 0,8 → 1,05; 0,6 → 1,15; 0,4 → 1,20. Hiçbir fark anlamlı değil (Holm p ≥ 0,54). Üretilen 80 kesitin 70'i 1 aldı. Düşük sıcaklık 1. seviyede kullanılan kod sayısını 258'den 104'e indirdi ve sessiz oranı 0,03'ten 0,17'ye çıkardı.

**Yorum:** Ç7 (yukarı yönlü sıcaklık, CFG, top-k) ile birlikte: örnekleme ayarları melodiyi düzeltmiyor; sorun modelin öğrendiği dağılımda. Tam üretim bu ölçekte tabana yakın, küçük iyileşmeler kulakla ayırt edilemez.

Kaynak: `experiments/ince_seviye_sicaklik_testi_transformer_style10/`

### 4.15 2. yol pilotu: hazır model (ACE-Step 1.5) ve LoRA ince ayarı

**Amaç:** Hazır bir müzik modeli verimize LoRA ile uyum sağlıyor mu? Sıfırdan eğittiğimiz modelle nasıl karşılaştırılıyor?

**Kurulum:**
- **Model:** ACE-Step 1.5 turbo DiT (8 adım, shift 3, 30 sn); söz/meta dil modeli kullanılmadı.
- **LoRA:** Side-Step "fixed" modu; rank 64, alpha 128, lr 1e-4, 100 epoch (önceden belirlenmiş kural: ≤ 8 sa). Veri: train'den her stilden 20 parça, sanatçı başına ≤ 2 (lofi'de 3), parça ortasından 60 sn, toplam 3,3 sa.
- **İstemler:** 40 validation parçasının etiketlerinden kurulan metinler.
- **Koşullar:** gerçek, sıfırdan (`transformer_style10_ton_kaydirma`), ace_sifir (ince ayarsız), ace_lora.
- **Kör dinleme:** 20 grup × 4 kesit; her kesite melodi, kalite ve stil için 1–5 puan.
- **İstatistik:** Ön kayıt sha256 `7eb6edd9…`; Wilcoxon testi, Holm düzeltmesi.

**Sonuç (ortalama puanlar, melodi / kalite / stil):**

| Koşul | Melodi | Kalite | Stil |
|---|---|---|---|
| gerçek | 4,70 | 4,75 | 4,65 |
| ace_sifir | 4,15 | 4,15 | 4,35 |
| ace_lora | 2,45 | 2,45 | 2,60 |
| sıfırdan | 2,10 | 1,90 | 2,10 |

- **LoRA'nın etkisi:** Stil −1,75 (17/20 grupta düşük, Holm p = 0,0008), kalite −1,70. Kalite koruması geçmedi, karar **Bozulma**. Ezberleme görülmedi.
- **İnce ayarsız ACE-Step ve sıfırdan model:** ACE-Step üç soruda da +2,0 ile +2,3 arasında önde (p ≤ 0,0003). Stilde gerçek müzikten ayırt edilemedi (p = 0,19).
- **CLAP:** Bozulmayı görmedi; gerçek müzikte bile stil doğruluğu %27,5.

**Yorum:**
- **Hazır model güçlü:** İnce ayarsız ACE-Step verimizin stillerinde sıfırdan modelden çok daha iyi müzik üretiyor. Bu karşılaştırmada iki sistem bugünkü hâlleriyle karşılaştırılıyor (22 kHz'e karşı 48 kHz). ACE-Step'in ön eğitim verisi FMA içeriyor olabilir; bu bir sınırlılık.
- **Bu LoRA ayarı modeli bozdu:** Kayıp 10. epoch'ta düzleşti, sonraki 90 epoch aşırı eğitim olabilir. Ayrıca Side-Step'in kendi belgesine göre "fixed" modu (sürekli zaman adımı + CFG bırakma) base/SFT içindir; damıtılmış turbo modeline uymaz.
- **Tanı testi:** Aynı adaptör yarım güçte bozulmuyor. Sorun epoch sayısı değil, adaptörün gücü.

**LoRA v2** (ön kayıt sha256 `aa29fa61…`):
- **Değişiklikler:**
  - alpha = rank (64), yani etkin güç v1'in yarısı.
  - 30 validation parçasında sabit gürültüyle ölçülen kayıpla erken durdurma (sabır 3 ölçüm, 5 epoch'ta bir).
  - 12 aday (epoch 25/50/100 × ölçek 0,25–1,0) dinlemesiz eleniyor:
    - PQ (Audiobox Aesthetics) ile kalite,
    - KAD (CLAP gömmeleri) ile verimize yakınlık,
    - ezberleme denetimi.
  - Dinlemeye yalnızca en iyi 2 aday giriyor.
- **Ölçü kontrolü:**
  - PQ önceden puanlanmış 80 kesitte kulakla uyuştu (ρ = 0,42, p = 0,0001).
  - KAD bozuk ama veriye yaklaşmış LoRA'yı "daha yakın" buldu. Bu yüzden ön kayda göre adaylar PQ ile sıralandı.
- **Eğitim:** Validation kaybı 1,215'ten 0,738'e indi; 50. epoch'tan sonra neredeyse düz kaldı, erken durdurma tetiklenmedi.
- **Ölçüler:**
  - 0,75 güce kadar PQ ince ayarsız modelle aynı düzeyde, KAD 97,5'ten 66–92'ye indi.
  - Tam güçte PQ yine düştü.
- **Son kör dinleme** (20 grup, kalite / stil):

| Koşul | Kalite | Stil |
|---|---|---|
| gerçek | 4,75 | 4,60 |
| LoRA ep100, yarım güç | 4,00 | 4,00 |
| LoRA ep25, yarım güç | 3,70 | 3,75 |
| ace_sifir | 3,55 | 3,55 |

- **Sonuç:** En iyi aday stilde +0,45 önde (8 grupta yüksek, 3 düşük), ama fark anlamlı değil (Holm p = 0,28).
- **Karar: Fark gösterilemedi.**
  - Bozulma giderildi.
  - Ezberleme yok.
  - Uyarlama yönü olumlu, ama 200 parçayla ve 20 grupla kanıtlanamadı.
**LoRA v3, tam veri** (ön kayıt sha256 `04203d36…`):
- **Kurulum:** Bütün 3.001 train parçasının ortadaki 60 saniyesi (50 sa), v2 ayarları, 0,5 güç, 20 epoch. Erken durdurma tetiklenmedi.
- **Kayıp:** Validation kaybı v2'den düşük (0,7245'e karşı 0,7382).
- **Otomatik ölçüler:** PQ aynı düzeyde (8,21; v2 8,19). KAD daha düşük (75,7; v2 81,9).
- **Son kör dinleme** (20 yeni grup, kalite / stil):
  - gerçek 4,50 / 4,25,
  - v3 3,85 / 3,85,
  - v2 3,75 / 3,90,
  - ace_sifir 3,35 / 3,45.
- **Testler:**
  - v3 − ace_sifir stilde +0,40 (Holm p = 0,44).
  - v3 − v2 stilde −0,05 (20 grubun 13'ünde eşit).
- **Karar: Tam veri kazanç getirmedi.**
- **v2'nin tekrarı:** v2'nin ince ayarsız modele üstünlüğü yeni istemlerde neredeyse aynı büyüklükte tekrarlandı (stil +0,45, kalite +0,40), ama yine anlamlı değil.
- **Sonuç:** Yarım güçteki LoRA'nın kulakta duyulan etkisi 200 parçada doymuş. 15 kat veri kaybı ve KAD'ı iyileştirdi, kulakta fark yaratmadı.
- **Arayüz:** Ön kayıt ince ayarsız modeli öneriyordu, ama bu bir ürün tercihi olduğu için arayüzde varsayılan LoRA v2 oldu. Makalede üstünlük iddia edilmiyor.

Kaynak: `experiments/hazir_model_pilotu/`

### 4.16 Hibrit pilot: hazır VAE gizil uzayında sıfırdan DiT

- **Kurulum:**
  - Donmuş ACE-Step 1.5 VAE.
  - Bu gizil uzayda kendi eğittiğimiz 40,9M parametreli DiT (flow matching), yalnızca stil etiketiyle koşullu.
  - Veri: train 3.001 parça / 202,6 sa.
  - Ön kayıt: `experiments/hibrit_gizil_pilotu/`.
- **Eğitim:**
  - 50.000 adım, 2,96 sa; `best.pt` 34.000. adım (val 1,145).
  - 35.800. adımda kayıp başlangıç düzeyine çöktü ve toparlanmadı.
- **Otomatik ölçüler:**
  - Kısa kapı geçti: PQ 7,03 ≥ 5,93.
  - E1 0/40.
  - KAD: hibrit 28,6; ace_sifir 97,5; sıfırdan (keşif) 162,9; gerçek 8,7.
- **Kör dinleme** (20 grup, tek dinleyici, 1–5):

| Kaynak | Melodi | Kalite | Stil |
|---|---|---|---|
| Gerçek | 4,85 | 4,85 | 4,75 |
| ACE-Step ince ayarsız | 3,45 | 3,70 | 3,80 |
| Sıfırdan (ton kaydırmalı Transformer) | 1,90 | 1,55 | 1,85 |
| Hibrit | 1,60 | 1,80 | 1,70 |

- **Hipotez testleri** (Holm düzeltmeli):
  - H1, kalite (hibrit − sıfırdan): +0,25, p_holm = 0,61.
  - H2, melodi (hibrit − sıfırdan): −0,30, p_holm = 0,61.
- **Karar (ön kayıtlı):** Fark gösterilemedi; sıfırdan sistem olduğu gibi kalır.
- **Yorum:**
  - Güçlü bir VAE, KAD'ı 162,9'dan 28,6'ya indirdi; yani doku/tını gerçeğe yaklaştı. Buna karşılık kulakta melodi ve kalite iyileşmedi.
  - Bu nedenle mevcut ölçekte darboğaz ses temsili ya da çözücü değil; üretici modelin müzikal yapıyı öğrenememesi.
  - Bu bulgu, seviye merdiveni testinin (4.12) gösterdiğiyle tutarlı: kayıp kaba seviyelerin üretiminde.

### 4.17 Hibrit v2: 120,7M DiT, QK-norm, EMA ve MIDI-REPA

**Kurulum:** Hibrit pilotla aynı veri ve ACE-Step VAE gizilleri; DiT 768 × 16 (120,7M), dikkatte QK-norm, EMA 0,9995, lr 1e-4, 4. bloktan Basic Pitch 88 tuş hedefli MIDI-REPA (BCE × 0,5), 24 saat eğitim. Ön kayıt: `experiments/hibrit_v2_repa/on_kayit_karar_kurali.md` (SHA-256 2ab4b201…).

**Eğitim:** Çökme ve geri dönüş olmadı. En iyi validation 140.000. adımda (val_flow 1,0871). REPA kaybı ~0,37'de düz kaldı.

**Otomatik ölçüler** (karara girmez; kaynak başına 100 kesit, 10 stil × 10 seed, 20 sn; tam tablo `experiments/hibrit_v2_repa/olcumler/olcum_tablosu.md`):

| Kaynak | FAD-CLAP ↓ | KAD ↓ | CLAP stil ↑ | Stil doğruluk ↑ | KL-PaSST ↓ | PQ ↑ | PC | CE ↑ | CU ↑ | E1 (/100) |
|---|---|---|---|---|---|---|---|---|---|---|
| gercek (taban) | 0,105 | 1,3 | 0,316 | 0,30 | 0,50 | 7,79 | 5,48 | 7,35 | 7,76 | 3 |
| hibrit_v2 | 0,313 | 22,3 | 0,299 | 0,33 | 0,41 | 7,50 | 5,57 | 7,22 | 7,44 | 7 |
| hibrit_v1 | 0,468 | 57,3 | 0,264 | 0,23 | 0,43 | 7,14 | 5,82 | 6,74 | 7,05 | 2 |
| sifirdan | 0,702 | 155,8 | 0,242 | 0,27 | 0,59 | 6,88 | 4,75 | 6,12 | 7,03 | 16 |
| ace_sifir | 0,481 | 149,2 | 0,266 | 0,19 | 0,45 | 8,30 | 5,30 | 7,67 | 8,27 | 1 |

**Melodi ölçüleri** (Basic Pitch; parantezde gerçeğe mutlak uzaklık, küçük daha iyi):

| Kaynak | Nota bulunan kare oranı | Nota başlangıcı / sn | Perde sınıfı entropisi | Ton netliği |
|---|---|---|---|---|
| gercek | 0,900 | 14,23 | 2,517 | 0,808 |
| hibrit_v2 | 0,933 (0,033) | 16,79 (2,55) | 2,507 (0,010) | 0,821 (0,013) |
| hibrit_v1 | 0,934 (0,034) | 22,73 (8,49) | 2,523 (0,006) | 0,809 (0,001) |
| sifirdan | 0,733 (0,167) | 11,15 (3,09) | 2,454 (0,063) | 0,749 (0,059) |
| ace_sifir | 0,822 (0,078) | 10,63 (3,61) | 2,696 (0,179) | 0,819 (0,011) |

**Tablo notları:**
1. **gercek satırı bir model değildir.** Referans (dinleme grubuna girmeyen validation parçalarının ortadaki 20 sn'si) iki yarıya bölünür ve yarılar birbirine karşı ölçülür. Bu, her ölçünün bu veriyle ulaşılabilir alt sınırıdır.
2. **FAD-CLAP:** Resmi LAION-CLAP müzik checkpoint'i (ATTM 2026'nın kullandığı model). FAD az örnekte yukarı doğru yanlıdır; 100 kesit literatürdeki binlerce kesitin altındadır. Değerler yalnızca bu tablonun kendi içinde karşılaştırılmalı, başka makalelerin FAD değerleriyle değil.
3. **KAD:** HF `laion/larger_clap_music` ses gömmeleri, yansız MMD, medyan bant genişliği. Az örnekte yansız olduğu için asıl dağılım ölçüsü budur.
4. **CLAP stil ve stil doğruluğu:** Metin istemi olmadığı için CLAP skoru "<stil> music" metnine kosinüs olarak hesaplandı. Doğruluk, 10 stil arasında sıfır-atış sınıflandırmadır; şans düzeyi 0,10. Gerçek müzikte bile 0,30 olması, CLAP'in bu stil etiketlerini zayıf ayırdığını gösterir; bu sütun kaba bir göstergedir.
5. **KL-PaSST:** Eşleşmiş metin olmadığından KL, kesitin AudioSet sınıf dağılımı ile aynı stildeki gerçek kesitlerin ortalama dağılımı arasında hesaplandı. hibrit_v2'nin (0,41) gerçek tabandan (0,50) düşük çıkması "gerçekten iyi" anlamına gelmez: model her stilde stil ortalamasına yakın, daha az çeşitli ses üretiyor olabilir.
6. **Audiobox Aesthetics:** PQ ses kalitesi, PC karmaşıklık, CE keyif, CU kullanışlılık (1–10). PC için "yüksek daha iyi" yönü yoktur. ace_sifir'in PQ/CE/CU'da önde olması, çok daha büyük veriyle eğitilmiş hazır bir model için beklenen bir sonuçtur.
7. **Melodi ölçüleri** notalı ve tonal içerik olup olmadığını gösterir, melodinin güzel ya da tutarlı olup olmadığını göstermez. hibrit_v1 dört ölçünün üçünde gerçeğe yakın olduğu hâlde dinlemede 2,00 aldı; bu ölçüler kulağın yerini tutmaz. hibrit_v1'in yüksek başlangıç hızı (22,7/sn) parçalı, titrek bir dokuya işaret eder.
8. **E1 ezberleme:** Kesitin en yakın train penceresine CLAP kosinüsü, validation'ın 99. yüzdeliğini aşıyorsa sayılır. Güvenlik sınırı 20/100'dür; hibrit_v2 7 ile sınırın altındadır. Gerçek tabanın 3 olması, eşiğin beklenen yanlış alarm düzeyini gösterir.
9. **Yön tutarlılığı:** Dağılım ve stil ölçülerinin hepsinde (FAD, KAD, CLAP stil, stil doğruluğu, KL) hibrit_v2 üretilen sistemler arasında gerçeğe en yakındır; Audiobox PQ/CE/CU'da yalnızca ACE'nin gerisindedir. Melodi ölçülerinde nota oranı ve başlangıç hızında en yakın sistemdir; perde entropisi ve ton netliğinde hibrit_v1 biraz daha yakındır, ancak bu iki ölçüde v1 ve v2 de gerçeğe çok yakındır (fark ≤ 0,013). Bu tablo, sınırda kalan dinleme sonucunun yönünü bağımsız olarak destekler; ancak ön kayıt gereği karara girmez.

**Kör dinleme** (tek dinleyici, 20 grup): melodi ortalamaları gerçek 4,85, hibrit_v2 2,55, hibrit_v1 2,00, sıfırdan 1,70. H1 (v2 − sıfırdan, melodi) +0,85, 14/4/2 grup, p = 0,029, Holm p = 0,057; H2 aynı. **Ön kayıtlı karar: fark gösterilemedi.** Dinleyici 80 kesitin 77'sinde üç soruya aynı puanı verdi; bu yüzden H1 ve H2 aslında aynı testtir ve Holm düzeltmesi tek testi iki kez cezalandırmıştır. Bu gözlem kararı değiştirmez.

**Sonradan bulunan kısıt (3 Aralık 2026):** MIDI-REPA hedefi olan Basic Pitch rulosu (`data/cache/basic_pitch_roll_25fps`) sesle hizalı değildi.
- **Sebep:** Rulo, Basic Pitch karelerini paketin sabitine göre saniyede 86 kare sayarak ortaladı. `run_inference`'ın gerçek kare hızı ortalama 86,58/sn.
- **Sonuç:** Hedef, sesin gerisinde zamanın yaklaşık %0,7'si kadar kaydı (50. saniyede ~0,35 sn, parçanın sonunda >1 sn).
- **v2 için anlamı:** REPA sinyalinin büyük kısmı yanlış karelere denk geldi. val_repa'nın düz kalması bununla uyumlu. v2'nin sonucu "REPA'nın etkisiz olduğu"nu göstermez.
- **Düzeltme:** `experiments/iki_asamali_zincir/asama1_seslestirici/kod/nota_rulosu.py` (README'de ayrıntı).

**Yorum:** Ölçek, kararlılık ve REPA yönü doğru: dağılım/stil ölçüleri ve ham dinleme ortalamaları v2 lehine. Ancak etki, bu veri ve tek dinleyiciyle ön kayıtlı eşiği geçmedi; v2 hâlâ gerçekten 2,3 puan geride. Kullanıcı kararı gereği sonraki yol hazır bir müzik modelinin ince ayarıdır.

### 4.18 Makalede anlatılacak sistemler (son haller, 3 Aralık 2026)

Yazım sırasında hangi sistemin nerede durduğunu ve kimin eğittiğini karıştırmamak için tutulan özet. Puanlar tek dinleyicili kör dinlemelerden (1–5). Farklı dinleme oturumlarının puanları doğrudan karşılaştırılmaz; her oturumun kendi gerçek referansı vardır.

| # | Sistem | Nerede | Ses kodlayıcı / çözücü | Kim eğitti | Kör dinleme |
|---|---|---|---|---|---|
| 1 | **Tamamen sıfırdan:** VQ-VAE → Transformer (ton kaydırmalı) → Renderer → Vocos | `models/sifirdan_en_iyi_2026-11-19/` (dondurulmuş, SHA-256 kontrollü) | Kendi VQ-VAE + renderer + Vocos | Dört bileşen de biz, sıfırdan | Melodi 1,90 (v1 oturumu, §4.16); 1,70 (v2 oturumu, §4.17) |
| 2 | **Hibrit v1:** 40,9M DiT | `experiments/hibrit_gizil_pilotu/checkpoints/best.pt` | **ACE-Step 1.5 VAE**, hazır, donmuş | Üretici biz, sıfırdan | Melodi 1,60 (v1 oturumu); 2,00 (v2 oturumu) |
| 3 | **Hibrit v2:** 120,7M DiT + QK-norm + EMA + MIDI-REPA | `experiments/hibrit_v2_repa/checkpoints/best.pt` | **ACE-Step 1.5 VAE**, hazır, donmuş (v1 ile aynı gizilleri kullanır) | Üretici biz, sıfırdan | Melodi 2,55 (v2 oturumu); bizim eğittiğimiz en iyi üretici |
| 4 | **ACE-Step 1.5 + LoRA ince ayarı** (v2, ep100, 0,5 güç; arayüz varsayılanı) | `experiments/hazir_model_pilotu/v2/aday_adaptorler/ep100` | ACE-Step'in kendisi | Hazır model; biz LoRA ile uyarladık | **Melodi sorulmadı.** Kalite / stil: 4,00 / 4,00 (v2 son dinlemesi); 3,75 / 3,90 (v3 oturumu). v3 (tam veri) ek kazanç getirmedi (§4.15) |
| 5 | **Aşama 1 sesleştirici:** 120,1M DiT, girdi olarak gerçek parçanın 88 tuşluk Basic Pitch rulosu (§4.19) | `experiments/iki_asamali_zincir/asama1_seslestirici/checkpoints/best.pt` | **ACE-Step 1.5 VAE**, hazır, donmuş | Üretici biz, sıfırdan | Melodi 3,95 / kalite 3,20 / stil 4,25 (Aşama 1 oturumu; gerçek 4,85, v2 2,20, sıfırdan 1,65). Notalar gerçek parçadan geldiği için üst sınır |
| 6 | **Aşama 2 besteci + zincir:** 120,1M RollDiT (stil → yumuşak rulo) → Aşama 1 sesleştirici (§4.21) | `experiments/iki_asamali_zincir/asama2_besteci/checkpoints/best.pt` (135.903. adım, 22,4 sa) | **ACE-Step 1.5 VAE**, hazır, donmuş | Besteci ve sesleştirici biz, sıfırdan | **Daha kötü** (6 Aralık 2026): melodi 2,00, hibrit v2 3,25 (fark −1,25, p = 0,0003); sıfırdan modelle farkı gösterilemedi (2,15). Karar: ince ayar yolu |
| — | ACE-Step 1.5, ince ayarsız (üst referans) | `tools/ACE-Step-1.5` | ACE-Step'in kendisi | Hazır | Melodi 3,45 (v1 oturumu) |

**Notlar:**
- **Hibrit v1 ve v2:** Ses kodlayıcı/çözücü olarak donmuş ACE-Step 1.5 VAE kullanır (25 kare/sn, 64 kanal; `data/cache/ace_vae_latents`). Sıfırdan eğitilen yalnızca üreticidir (DiT). Bu yüzden makalede "tamamen sıfırdan" diye sunulmaz (`experiments/hibrit_v2_repa/on_kayit_karar_kurali.md` §6).
- **LoRA pilotunun puanları:** İlk dinlemede (LoRA v1, tam güç) melodi de soruldu (ince ayarsız ACE-Step 4,15; LoRA v1 2,45). Arayüzdeki yarım güçlü LoRA'nın (v2) ve v3'ün dinlemelerinde melodi sorulmadı, yalnızca kalite ve stil soruldu. Bu yüzden 4. satırın puanları 1–3. satırlarla aynı soruya ait değildir.
- **Devam eden iş:** İki aşamalı zincir (besteci → nota koşullu sesleştirici), `experiments/iki_asamali_zincir/PLAN.md`. Sonuçlanınca bu tabloya eklenir.

### 4.19 Aşama 1: nota koşullu sesleştirici (devam ediyor; 3 Aralık 2026)

**Kurulum:**
- **Plan ve ön kayıt:** `experiments/iki_asamali_zincir/asama1_seslestirici/` (ön kayıt SHA-256 `5ecaacfd…2bc6`).
- **Model:** v2 gövdesi, 120,1M parametre, rastgele başlangıç. Her gizil karesine zamanı düzeltilmiş 88 tuşluk Basic Pitch rulosu Linear(88 → 768) ile girdi olarak eklenir.
- **Aynı kalanlar:** Gizil, doğrulama seti (299 parça) ve eğitim ayarları v2 ile aynıdır.
- **Kısa deneme kapısı geçti** (16.000. adım): sessiz/NaN 0/10, PQ 7,78, gürültü 5,43 (eşik ≥ 5,93).

**Doğrulama kaybı karşılaştırması:** Aynı ölçü (val_flow, rectified-flow MSE), aynı ACE-Step 1.5 VAE gizilleri ve aynı doğrulama parçaları.

| Deney | 44.000. adım | 84.000. adım | En iyi val_flow | Kaynak |
|---|---|---|---|---|
| Hibrit v1 (40,9M, §4.16) | — | — | 1,1457 (50.000. adım, erken durma) | `experiments/hibrit_gizil_pilotu/uretim.log` |
| Hibrit v2 REPA (120,7M, §4.17) | 1,1258 | 1,0950 | 1,0871 (140.000. adım, 24 saat sonu) | `experiments/hibrit_v2_repa/uretim.log` |
| **Sesleştirici (120,1M)** | **0,9870** | **0,9585** | eğitim sürüyor (84.000 / 142.248) | `experiments/iki_asamali_zincir/asama1_seslestirici/uretim.log` |

- **Sonuç:** Sesleştirici, v2'nin 24 saatte ulaştığı en iyi değeri (1,087) yaklaşık 22.000. adımda geçti. Bu, v2'nin yaklaşık altıda biri kadar adım demek. Kayıp, gizil uzaydaki deneylerde ilk kez 1'in altına indi.
- **Doğrudan karşılaştırılamaz:** Sesleştirici her karede o anda çalan notaları girdi olarak alır; v1 ve v2 yalnızca stil koşulu alır. Sesin bir kısmı girdiden okunabildiği için kaybın düşmesi beklenir. Bu fark, nota koşulunun modele ulaştığını ve kullanıldığını gösterir. Daha melodik müzik ürettiğini göstermez.
- **Karar ölçüsü değildir:** Ön kayda göre karar yalnızca kör dinlemedeki melodi farkıyla verilir (sesleştirici − v2 ≥ +0,5 ve Wilcoxon p < 0,05).
- **Sıfırdan modelle karşılaştırılmaz:** Tamamen sıfırdan sistemin kaybı farklı bir kodlayıcı ve gizil uzayda hesaplandığı için aynı ölçekte değildir.
- **Son değer:** Eğitim 24 saat bütçenin sonunda, 142.248. adımda bitti (4 Aralık 02:18). En iyi val_flow 0,9509 son adımdaydı; eğitimde hiç geri alma olmadı.

**Kör dinleme (4 Aralık 2026; tek dinleyici, 20 grup × 4 kesit, 1–5).** Kaynak: `asama1_seslestirici/dinleme/sonuc_zeynep.json` (`kod/analiz.py`).

| Kaynak | Melodi | Kalite | Stil |
|---|---|---|---|
| gercek | 4,85 | 4,90 | 4,90 |
| **seslestirici** | **3,95** | **3,20** | **4,25** |
| hibrit_v2 | 2,20 | 2,25 | 2,30 |
| sifirdan | 1,65 | 1,50 | 1,70 |

- **Ana hipotez (H1, seslestirici − hibrit_v2, melodi):** fark +1,75. 15 grupta yüksek, 5 grupta eşit, hiçbirinde düşük değil. Wilcoxon p = 0,00055. Ön kayıttaki iki şart da sağlandı (≥ +0,5 ve p < 0,05) → **Geçti**.
- **Raporlanan diğer farklar (karara girmez):**
  - Sesleştirici − v2: kalite +0,95 (p = 0,0024), stil +1,95 (p = 0,0005).
  - Sesleştirici − sıfırdan: melodi +2,30, kalite +1,70, stil +2,55 (hepsi p < 0,003).
  - Sesleştirici − gerçek: melodi −0,90, kalite −1,70, stil −0,65. En büyük açık kalitede; 20 grubun 19'unda sesleştirici gerçek kaydın altında.
- **Halo uyarısı:** 80 kesitin 49'unda üç soruya aynı puan verildi. Kalite ve stil puanları melodiden bağımsız okunmamalı.

**Otomatik ölçüler (99 ölçüm kesiti; karara girmez).** Kaynak: `asama1_seslestirici/olcumler/olcum_tablosu.md`.

| Kaynak | FAD-CLAP ↓ | KAD ↓ | CLAP stil ↑ | KL-PaSST ↓ | PQ ↑ | Nota takibi F1 ↑ | Kroma r ↑ |
|---|---|---|---|---|---|---|---|
| gercek | 0,143 | 6,8 | 0,279 | 0,46 | 7,71 | 0,953 | 0,994 |
| vae_tavan (gerçek gizilin VAE ile çözülmesi) | 0,201 | 10,0 | 0,273 | 0,36 | 7,77 | 0,749 | 0,952 |
| seslestirici | 0,389 | 26,1 | 0,251 | 0,40 | 7,87 | 0,750 | 0,945 |
| hibrit_v2 | 0,331 | 25,9 | 0,299 | 0,39 | 7,50 | — | — |
| sifirdan | 0,724 | 161,3 | 0,242 | 0,58 | 6,88 | — | — |

- **Nota takibi VAE tavanında:** Sesleştiricinin verilen notaları takip etmesi (F1 0,750, kroma r 0,945), gerçek gizillerin VAE'den geçirilmiş hâliyle (0,749 / 0,952) aynı düzeyde. Yani notalar, bu VAE'nin izin verdiği kadar doğru seslendiriliyor.
- **Dinleme ile uyuşmayan ölçüler:** FAD-CLAP ve CLAP stil puanında sesleştirici v2'den biraz kötü (0,389 vs 0,331; 0,251 vs 0,299), KAD'da eşit. Dinlemedeki büyük stil farkı CLAP ölçülerinde görünmüyor.
- **Melodi ölçüleri:** Perde entropisi referansa en yakın sistem sesleştirici (uzaklık 0,010). Başlangıç hızı da v2'den daha yakın (1,46 vs 2,79).

**Yorum ve sınırlar:**
- **Yorum:** Sıfırdan eğitilen bir üretici, notalar verildiğinde melodik müzik üretebiliyor. Bizim veri ölçeğimizde darboğaz "notaları sese çevirmek" değil, "notaları üretmek".
- **Üst sınır:** Bu sonuç zincirin üst sınırıdır. Sesleştirici gerçek parçanın notalarını alır; melodinin bestesi gerçek parçadan gelir. Zincirin kendi başına melodi üretip üretemediği Aşama 2'de (besteci) test edilir.
- **Tek dinleyici:** Sonuç tek dinleyiciye dayanıyor.
- **Benzerlik ipucu:** Dinleyici aynı gruptaki gerçek kesitle sesleştirici kesitinin benzerliğini fark edebilir; körleme bunu tam engellemez.
- **"Tamamen sıfırdan" değil:** Sistem hazır ACE-Step VAE ve Basic Pitch kullanır.

### 4.20 Aşama 2 ön kontrolü: sesleştirici transpoze ve keskin rulolara dayanıklı mı? (4 Aralık 2026)

**Amaç:** Bestecinin eğitiminden önce, eğitimsiz bir kontrolle iki kararı vermek: transpozisyon aralığı ve rulo biçimi. Gerekçesi şu: Polyffusion ve FGG temiz, vuruş ızgarasındaki piyano MIDI'siyle 12 ton kullanıyor; Maman ve ark. (TASLP 2025) ses tarafında ±2 kullanıyor; bizim rulo ise miks kayıt transkripsiyonu.

**Yöntem:**
- **Model:** Aşama 1'in eğitilmiş sesleştiricisi.
- **Girdi:** 99 ölçüm parçasının değiştirilmiş ruloları.
- **Ölçüler:** Nota takibi F1 (Basic Pitch, eşik 0,3, koşulun kendi rulosuna karşı) ve Audiobox PQ.
- **Güvenli koşul:** Ortalama, tabandan "yalnızca tohum değişince" oluşan farkın 2·SE'sinden fazla düşmüyorsa. Bant: F1 0,0035, PQ 0,052.
- **Ön kayıt:** `experiments/iki_asamali_zincir/asama2_besteci/on_kontrol/on_kayit.md`, SHA-256 `a1ebeeb4…c7ff`.
- **Sonuç dosyaları:** `on_kontrol/olcumler/sonuc.json` ve `nota_takibi_kesitler.csv`.

| Koşul | F1 | Kroma r | PQ | Güvenli |
|---|---|---|---|---|
| taban (değişmemiş rulo) | 0,750 | 0,945 | 7,87 | — |
| tekrar (farklı tohum) | 0,749 | 0,944 | 7,84 | — |
| −6 yarım ses | 0,709 | 0,910 | 5,67 | hayır |
| −4 | 0,729 | 0,923 | 6,06 | hayır |
| −2 | 0,736 | 0,926 | 6,67 | hayır |
| +2 | 0,758 | 0,948 | 7,46 | hayır |
| +4 | 0,755 | 0,946 | 7,42 | hayır |
| +6 | 0,755 | 0,945 | 7,47 | hayır |
| keskin (0/1) | 0,289 | 0,479 | 6,79 | hayır |

**Kararlar (ön kayıt kuralıyla):**
1. Bestecide **transpozisyon yok**.
2. Besteci **yumuşak rulo** üretmeli. Rulo difüzyonu kararı doğrulandı.

**Gözlemler:**
- **Yukarı kaydırma:** Sesleştirici notaları yine takip ediyor (F1 0,755–0,758), ama ses kalitesi yaklaşık 0,4 PQ düşüyor.
- **Aşağı kaydırma:** Hem takip hem kalite belirgin bozuluyor (−6'da PQ 5,67).
- **Olası açıklama:** Miks transkripsiyonundaki bas ve bateri kaynaklı pes "notalar", gerçekte bulunmadıkları bir ses aralığına kayıyor. Bu, Maman ve ark.'nın "geniş kaydırma fayda getirmedi" bulgusuyla ve NotaGen'in ses aralığı uyarısıyla tutarlı.
- **Keskin rulo:** Takip çöküyor (F1 0,29). Sesleştirici Basic Pitch'in yumuşak olasılıklarına bağlı.
- **Sınırlar:**
  - Ölçüm otomatik; dinleme yapılmadı.
  - Kural, bilerek katı tutuldu (bant yalnızca tohum gürültüsü).
  - Transpozisyonun bestecide fayda getirip getirmeyeceğini değil, sesleştiricinin kaydırılmış rulolara dayanıklı olmadığını gösterir. Besteci transpozisyonla eğitilseydi, çıktısında gerçek veride olmayan ses aralıkları da bulunacaktı.

### 4.21 Aşama 2: besteci, ilk deneme kapıda kaldı; kapı yeniden tasarlandı (4–5 Aralık 2026)

**Kurulum:**
- **Model:** RollDiT, 120,1M parametre, rastgele başlangıç. Aşama 1 / v2 gövdesi; 88 tuşluk yumuşak rulo (750 kare, 25 kare/sn) üretir; tek koşul stil.
- **Veri:** 3.001 train, 299 validation parçasının Basic Pitch ruloları. Transpozisyon yok (§4.20).
- **Ön kayıt:** `experiments/iki_asamali_zincir/asama2_besteci/on_kayit_karar_kurali.md`, SHA-256 `a323294d…da3a` (eğitim logundaki değerle aynı).
- **Eğitim:** 4 Aralık 19:09'da başladı; 0,636 sn/adım; bütçe 135.903 adım (24 saat).

**Doğrulama kaybı** (`asama2_besteci/uretim.log`): 0. adım 1,819 → 4.000. adım 0,805 → 8.000. adım 0,472 → 12.000. adım 0,419 → 16.000. adım 0,343. Her ölçümde yeni en iyi değer; düşüş sürüyordu.

**Kısa deneme kapısı (16.000. adım, saf eğitimin 2,65. saati; ön kayıt sürüm 1 §3).** Değerler o denemenin logundan buraya aktarıldı; denemenin dosyaları kullanıcı kararıyla silindi (5 Aralık).

| Şart | Gereken | Sonuç | Durum |
|---|---|---|---|
| Ses: sessiz/NaN | ≤ 5/10 | 0/10 | geçti |
| Ses: ortalama Audiobox PQ | ≥ 5,93 (gürültü 5,43 + 0,5) | 7,62 | geçti |
| Notalar: süreklilik ≥ 0,873 (validation 1. yüzdeliği) olan rulo | ≥ 5/10 | **0/10** (0,33–0,66, ortanca 0,49) | **kaldı** |

- **Karar (ön kayıt §3):** "Kısa denemede başarısız". Eğitim 21:51'de kendiliğinden durdu.
- **Karşılaştırma için:** Hiç eğitilmemiş bestecide süreklilik ≈ 0, gerçek validation rulolarında 0,849–0,98 (ortanca 0,945). Besteci ikisinin arasında; gürültü değil, ama gerçek düzeyde de değil.

**Teşhis (5 Aralık 2026; karara girmez, aynı `best.pt`, aynı 10 tohum).** Kod: geçici klasördeki `teshis.py`; sonuçlar bu satırlarda.
- **Örnekleme ayarları etkisiz:** 50/100/200 adım ve CFG 1 ya da 3 ile süreklilik ortancası 0,46–0,49 aralığında kaldı; hiçbir rulo eşiğe ulaşmadı. Sorun örneklemede değil, modelde.
- **Titreşim kareden kareye:** Bestecide süreklilik lag-1'de 0,49, lag-5'te 0,41; neredeyse aynı. Gerçek rulolarda 0,945'ten 0,577'ye düşüyor. Yani bestecinin rulosunda uzun süreli bir yapı var, ama üstüne kareden kareye bağımsız bir titreşim binmiş.
- **Titreşim notaların kendisinde de var:** Ardışık kareler arasındaki ortalama mutlak fark, aktif notalarda (> 0,3) bestecide 0,0098, gerçekte 0,0038 (2,6 kat). Taban bölgesinde (≤ 0,3) 0,0148'e karşı 0,0054. Notalar sabit tutulmuyor, titriyor.
- **Ses şartı neden geçti:** Sesleştirici titreşen rulolardan da temiz ses üretiyor (PQ 7,62; Aşama 1 kapısında 7,78). Bu, ön kayıtta nota şartının neden eklendiğini doğruluyor (§3: öğrenmemiş besteci yalnız ses şartıyla geçiyordu).

**Sınırlar:**
- **Kapının eşiği:** Eşik, yalnızca "hiç öğrenmemiş" (≈ 0) ile "gerçek" (≥ 0,85) arasındaki ayrıma göre seçildi. 2,65 saat eğitilmiş, kısmen öğrenmiş bir modelin hangi değeri alacağı önceden denenmedi. Kapı, gerçek düzeyde süreklilik istiyor.
- **Eğitim süresi:** Bu sonuç 24 saatlik bütçenin yaklaşık %11'inde alındı. Daha uzun eğitimin titreşimi giderip gidermeyeceği bilinmiyor.
- **Dinleme yapılmadı:** Ön kayda göre kapıda kalan model dinlemeye girmez.

**Sonrası (5 Aralık 2026, kullanıcı kararları):**
- 00:43'te kayıtlı bir sapmayla (8. ve 16. saatte aynı kapı) eğitime devam edildi. 01:04'te (17.900. adım) kullanıcı durdurdu, çünkü bu kayıt da gerçek düzey eşiğini koruyordu.
- **Karar:** Kapı yanlış tasarlanmıştı. Bütçenin %11'inde "gerçek müzik düzeyi" istiyordu; oysa amacı "model öğreniyor mu?" sorusunu cevaplamaktı. İlk denemenin bütün dosyaları silindi ve Aşama 2 baştan koşuluyor.
- **Ön kayıt sürüm 2** (`asama2_besteci/on_kayit_karar_kurali.md`, son SHA-256 `765655cb…621d`):
  - Eğitim içinde tek kontrol: saf eğitimin her 12 saatinde (12. saat ve 24. saat/son), 10 rulonun süreklilik ortancası öğrenmemiş modelin en yüksek değerinden (0,010) büyük mü?
  - Değilse eğitim durur ("öğrenme yok").
  - Ses (PQ) ve gerçek düzeydeki rulo sayısı yalnızca raporlanır. Kalite kararı dinlemede verilir.
  - Geri kalan her şey sürüm 1 ile aynı.
  - İzleme (karara girmez): her validation'da 10 rulonun sürekliliği `egriler/sureklilik.csv`'ye yazılır. Bu izleme, sürüm 2'nin ilk koşusu (01:17) yaklaşık 1 saat sonra durdurularak eklendi; koşu baştan başlatıldı.
- **Makale için:** Bu ilk deneme ve kapının yeniden tasarlanması yöntem bölümünde açıkça yazılmalı. Kapı, sonucu görüldükten sonra değişti.

**Yeni koşu: süreklilik eğrisi (5 Aralık 2026, 01:32'de başladı; izleme, karara girmez).** Kaynak: `asama2_besteci/egriler/sureklilik.csv` ve `uretim.log`. Her satırda EMA modelinin aynı 10 tohumdan ürettiği rulolar ölçülür (kesilen 20 sn).

| Adım | Saf eğitim (sa) | val_flow | Süreklilik ortancası | En düşük – en yüksek | Gerçek düzeydeki rulo (≥ 0,873) |
|---|---|---|---|---|---|
| 0 | 0 | 1,819 | 0,000 | — (en yüksek 0,010) | 0/10 |
| 4.000 | 0,66 | 0,805 | −0,001 | −0,013 – 0,014 | 0/10 |
| 8.000 | 1,33 | 0,472 | 0,007 | −0,009 – 0,027 | 0/10 |
| 12.000 | 1,99 | 0,419 | 0,030 | 0,011 – 0,050 | 0/10 |
| 16.000 | 2,65 | 0,344 | 0,488 | 0,336 – 0,675 | 0/10 |
| 20.000 | 3,31 | 0,294 | 0,907 | 0,874 – 0,941 | 10/10 |
| 24.000 | 3,97 | 0,281 | 0,944 | 0,922 – 0,964 | 10/10 |
| 28.000 | 4,63 | 0,274 | 0,943 | 0,910 – 0,966 | 10/10 |
| 32.000 | 5,29 | 0,271 | 0,952 | 0,907 – 0,969 | 10/10 |
| 36.000 | 5,96 | 0,268 | 0,953 | 0,908 – 0,971 | 10/10 |
| 40.000 | 6,62 | 0,266 | 0,953 | 0,906 – 0,970 | 10/10 |
| 44.000 | 7,28 | 0,264 | 0,951 | 0,905 – 0,974 | 10/10 |
| 48.000 | 7,94 | 0,262 | 0,942 | 0,919 – 0,975 | 10/10 |
| 52.000 | 8,60 | 0,2607 | 0,942 | 0,898 – 0,979 | 10/10 |
| 56.000 | 9,26 | 0,2594 | 0,941 | 0,885 – 0,976 | 10/10 |
| 60.000 | 9,92 | 0,2583 | 0,935 | 0,897 – 0,969 | 10/10 |
| 64.000 | 10,58 | 0,2574 | 0,936 | 0,901 – 0,974 | 10/10 |
| 68.000 | 11,23 | 0,2566 | 0,938 | 0,911 – 0,979 | 10/10 |
| 72.000 | 11,89 | 0,2558 | 0,944 | 0,907 – 0,977 | 10/10 |
| 76.000 | 12,55 | 0,2552 | 0,938 | 0,901 – 0,981 | 10/10 |
| 76.000 (kontrol) | 12,55 | — | **0,938** (12. saat kontrolü, `best.pt`) | 0,901 – 0,980 | 10/10 |
| 80.000 | 13,20 | 0,2546 | 0,930 | 0,907 – 0,977 | 10/10 |
| 84.000 | 13,86 | 0,2540 | 0,939 | 0,887 – 0,977 | 10/10 |
| 88.000 | 14,52 | 0,2534 | 0,941 | 0,909 – 0,979 | 10/10 |
| 92.000 | 15,17 | 0,2530 | 0,941 | 0,895 – 0,978 | 10/10 |
| 96.000 | 15,83 | 0,2527 | 0,941 | 0,896 – 0,978 | 10/10 |
| 100.000 | 16,49 | 0,2524 | 0,940 | 0,888 – 0,978 | 10/10 |
| 104.000 | 17,14 | 0,2521 | 0,940 | 0,891 – 0,976 | 10/10 |
| 108.000 | 17,80 | 0,2519 | 0,946 | 0,885 – 0,981 | 10/10 |
| 112.000 | 18,46 | 0,2517 | 0,952 | 0,893 – 0,981 | 10/10 |
| 116.000 | 19,12 | 0,2515 | 0,945 | 0,893 – 0,978 | 10/10 |
| 120.000 | 19,78 | 0,2514 | 0,943 | 0,883 – 0,979 | 10/10 |
| 124.000 | 20,44 | 0,2512 | 0,946 | 0,877 – 0,978 | 10/10 |
| 128.000 | 21,10 | 0,2511 | 0,944 | 0,878 – 0,979 | 10/10 |
| 132.000 | 21,76 | 0,2511 | 0,943 | 0,874 – 0,979 | 10/10 |
| 135.903 (son) | 22,40 | 0,2509 | 0,941 | 0,883 – 0,978 | 10/10 |

- **Ani geçiş:** Süreklilik ilk 2 saat ≈ 0'da kaldı, 16.000. adımda 0,49'a, 20.000. adımda (40 dakika sonra) 0,91'e çıktı. 24.000. adımdan beri gerçek validation rulolarının ortancasıyla (0,945) aynı düzeyde.
- **İlk denemeyle tutarlı:** 16.000. adımdaki değer ilk denemeyle neredeyse aynı (0,488 / 0,485). Sürüm 1'in kapısı modeli, notaların oturmasından yaklaşık 40 dakika önce durdurmuştu.
- **Sınır:** Süreklilik yalnızca notaların kareden kareye kararlı tutulup tutulmadığını ölçer; melodinin iyi olup olmadığını göstermez. O soru kör dinlemede cevaplanır.
- **12. saat kontrolü (ön kayıt sürüm 2 §3) geçti** (5 Aralık 14:14, 76.000. adım, saf eğitim 12,55 sa). Kaynak: `asama2_besteci/kontrol_12s/sonuc.json`.
  - Karar ölçüsü: süreklilik ortancası 0,938; şart > 0,010 (öğrenmemiş modelin en yüksek değeri).
  - Yalnızca raporlananlar: gerçek düzeyde rulo 10/10; zincir sessiz/NaN 0/10; Audiobox PQ 7,44 (saf gürültü 5,43). Stil başına PQ en düşük newage 6,50, en yüksek jazz 8,16.
  - Stil başına değerler (her stil için tek rulo ve tek ses kesiti, tohum = stil sırası):

    | Stil | Süreklilik | Audiobox PQ | Rulo ortalaması |
    |---|---|---|---|
    | ambient | 0,964 | 6,67 | 0,122 |
    | chillout | 0,901 | 6,71 | 0,115 |
    | classical | 0,942 | 7,60 | 0,106 |
    | easylistening | 0,980 | 7,59 | 0,122 |
    | electronic | 0,953 | 7,92 | 0,127 |
    | jazz | 0,923 | 8,16 | 0,122 |
    | lofi | 0,933 | 7,56 | 0,114 |
    | newage | 0,929 | 6,50 | 0,114 |
    | other | 0,924 | 7,83 | 0,123 |
    | soundtrack | 0,976 | 7,89 | 0,123 |
    | **Ortanca / ortalama** | **0,938** (ortanca) | **7,44** (ortalama) | — |

  - Karşılaştırma eşikleri: gerçek düzey sürekliliği 0,873 (validation rulolarının 1. yüzdeliği), 10 stilin hepsi üstünde. Saf gürültü PQ 5,43; sürüm 1'deki ses şartı 5,93, hepsi üstünde. Rulo ortalaması = rulodaki bütün hücrelerin ortalama değeri (0–1); train rulolarında 0,122 (`rulo_istatistik.json`), bestecide 0,106–0,127.
  - Gözlem: PQ'nun en düşük olduğu stiller newage, ambient ve chillout (6,50–6,71); en yüksek jazz (8,16). Stil başına tek kesit olduğu için yalnızca bir gözlemdir.
- **Kontrol satırı:** 12. saat kontrolü `best.pt` ile yapılır; izleme satırları ise o anki EMA modeliyle. Bu yüzden 76.000. adımda iki değer var.
- **Eğitimin sonu (6 Aralık 2026, 00:12):**
  - Bütçe doldu: 135.903 / 135.903 adım, 22,40 saat saf eğitim (24 saatlik bütçeye doğrulama süreleri de dahil). Erken durdurma ve geri sarma olmadı (rollback 0).
  - En iyi doğrulama kaybı 0,25094, son adımda. Kayıp her ölçümde yeni en iyi değeri verdi, ama düşüş çok yavaşladı (18,5 sa → 22,4 sa: 0,2517 → 0,2509).
  - `best.pt` = son adım (135.903).
- **24. saat kontrolü ('öğreniyor mu?', 2/2):** GEÇTİ. Kaynak: `asama2_besteci/kontrol_24s/sonuc.json`, `uretim.log`.
  - Eğitim kontrolden önce bittiği için kontrol, ön kayıt §3'e göre eğitimin sonunda `best.pt` ile yapıldı.
  - Karar ölçüsü: süreklilik ortancası 0,941; şart > 0,010.
  - Yalnızca raporlananlar: gerçek düzeyde rulo 10/10; zincir sessiz/NaN 0/10; Audiobox PQ 7,40 (saf gürültü 5,43). Stil başına PQ en düşük classical 6,51, en yüksek jazz 8,14.
  - Stil başına değerler (her stil için tek rulo ve tek ses kesiti, tohum = stil sırası):

    | Stil | Süreklilik | Audiobox PQ | Rulo ortalaması |
    |---|---|---|---|
    | ambient | 0,954 | 6,85 | 0,122 |
    | chillout | 0,883 | 7,00 | 0,115 |
    | classical | 0,944 | 6,51 | 0,106 |
    | easylistening | 0,976 | 7,41 | 0,120 |
    | electronic | 0,959 | 7,88 | 0,125 |
    | jazz | 0,920 | 8,14 | 0,121 |
    | lofi | 0,939 | 8,00 | 0,113 |
    | newage | 0,926 | 6,91 | 0,112 |
    | other | 0,925 | 7,82 | 0,124 |
    | soundtrack | 0,978 | 7,45 | 0,122 |
    | **Ortanca / ortalama** | **0,941** (ortanca) | **7,40** (ortalama) | — |

  - Gözlem: 12. saate göre ortanca süreklilik ve ortalama PQ hemen hemen aynı (0,938 → 0,941; 7,44 → 7,40). Stil başına PQ sıralaması değişti (örneğin classical 7,60 → 6,51, lofi 7,56 → 8,00); stil başına tek kesit olduğu için bu fark yorumlanmaz.
- **Sonrası:** Ölçüm kesitleri, dinleme kesitleri ve iki dinleme sayfası 6 Aralık 00:26'da hazırlandı. Nesnel ölçüm tablosu, körleme gereği dinleme bitene kadar açılmadı.

#### Kör dinleme sonucu (6 Aralık 2026): Daha kötü → ince ayar yolu

Kaynak: `asama2_besteci/dinleme/sonuc_zeynep.json` (`kod/analiz.py --listener zeynep`, ön kayıt SHA-256 `765655cb…621d`). Tek dinleyici, 20 grup, hepsi eksiksiz. Testler eşleştirilmiş Wilcoxon.

**Ortalama puanlar (1–5):**

| Kaynak | Melodi | Kalite | Stil |
|---|---|---|---|
| gerçek | 4,95 | 4,95 | 4,95 |
| hibrit v2 | 3,25 | 2,90 | 3,30 |
| sıfırdan | 2,15 | 2,05 | 2,15 |
| **zincir** | **2,00** | **1,85** | **1,95** |

**Ön kayıtlı karar (H1, zincir − hibrit v2, melodi):** fark −1,25; zincir 0 grupta yüksek, 4 grupta eşit, 16 grupta düşük; p = 0,0003. Anlamlı negatif → **"Daha kötü": sonuç raporlanır → ince ayar yolu** (ön kayıt §5, PLAN §3).

**Raporlanan, karara girmeyen:**

| Karşılaştırma | Fark | Yüksek / eşit / düşük | p |
|---|---|---|---|
| zincir − hibrit v2, kalite | −1,05 | 0 / 5 / 15 | 0,0004 |
| zincir − hibrit v2, stil | −1,35 | 0 / 3 / 17 | 0,0002 |
| zincir − sıfırdan, melodi | −0,15 | 13 / 1 / 6 | 0,87 |
| zincir − sıfırdan, kalite | −0,20 | 11 / 3 / 6 | 0,81 |
| zincir − sıfırdan, stil | −0,20 | 11 / 3 / 6 | 0,61 |
| zincir − gerçek, melodi / kalite / stil | −2,95 / −3,10 / −3,00 | 0 / 0 / 20 (üçünde de) | < 0,0001 |
| hibrit v2 − gerçek, melodi / kalite / stil | −1,70 / −2,05 / −1,65 | 0/1/19, 0/0/20, 0/3/17 | < 0,001 |
| sıfırdan − gerçek, melodi / kalite / stil | −2,80 / −2,90 / −2,80 | 0 / 4 / 16 (üçünde de) | < 0,001 |

- **Zincir ile sıfırdan model:** Ortalamalar neredeyse aynı (fark −0,15). Zincir 13 grupta 1 puan yüksek, 6 grupta 2–4 puan düşük. Yani zincir çoğu grupta biraz iyi, birkaç grupta ise belirgin kötü.
- **Aynı puan:** 80 kesitin 60'ına üç soruda da aynı puan verildi. Üç soru büyük ölçüde birlikte hareket ediyor.

**Piyano kontrolü (yalnızca notalar, sade ton; ana sayfadan sonra dinlendi):**

| Kesit | Melodi |
|---|---|
| gerçek parçanın notaları | 4,00 |
| bestecinin notaları | 2,40 |

Fark −1,60; besteci 3 grupta yüksek, 1 grupta eşit, 16 grupta düşük; p = 0,0014. Besteci notaları, ses modeline girmeden önce de gerçek notalardan açıkça kötü.

**Nesnel ölçüm tablosu** (`olcumler/olcum_tablosu.md`, 99 ölçüm kesiti, karara girmez; dinlemeden sonra açıldı):

| Kaynak | FAD-CLAP ↓ | KAD ↓ | CLAP stil ↑ | Stil doğruluk ↑ | KL-PaSST ↓ | PQ ↑ | CE ↑ | CU ↑ | E1 |
|---|---|---|---|---|---|---|---|---|---|
| referans | 0,154 | 2,2 | 0,337 | 0,36 | 0,50 | 7,83 | 7,39 | 7,81 | 2 |
| gerçek | 0,143 | 6,8 | 0,279 | 0,19 | 0,46 | 7,71 | 7,27 | 7,68 | 2 |
| sesleştirici (gerçek notalar) | 0,389 | 26,1 | 0,251 | 0,15 | 0,40 | 7,87 | 7,22 | 7,75 | 0 |
| **zincir** | 0,538 | 90,1 | 0,272 | 0,19 | 0,44 | 7,38 | 6,56 | 7,30 | 8 |
| hibrit v2 | 0,331 | 25,9 | 0,299 | 0,33 | 0,39 | 7,50 | 7,22 | 7,44 | 7 |
| sıfırdan | 0,724 | 161,3 | 0,242 | 0,27 | 0,58 | 6,88 | 6,12 | 7,03 | 16 |

**Nota rulosu ölçüleri** (kesilen 20 sn; parantezde referansa uzaklık):

| Kaynak | Süreklilik | Aktif kare | Çok seslilik | Başlangıç/sn | Perde entropisi | Ton netliği | E1_rulo |
|---|---|---|---|---|---|---|---|
| referans | 0,942 | 0,898 | 2,78 | 9,06 | 2,58 | 0,800 | 0/180 |
| gerçek | 0,943 | 0,901 | 2,73 | 8,55 | 2,40 | 0,813 | 3/99 |
| besteci | 0,949 (0,006) | 0,765 (0,133) | 1,93 (0,85) | 5,70 (3,36) | 2,24 (0,34) | 0,704 (0,096) | 3/99 |

- **Ölçüler dinlemeyle uyumlu:** Zincir FAD ve KAD'de hibrit v2'den kötü (0,538 / 90,1; 0,331 / 25,9). Sıfırdan modelden iyi (0,724 / 161,3).
- **Bestecinin eksiği:** Notalar sürekli tutuluyor (süreklilik gerçek düzeyde), ama besteci daha az ve daha seyrek nota yazıyor. Çok seslilik 1,93 (gerçek 2,73), saniyede nota başlangıcı 5,70 (gerçek 8,55), ton netliği 0,704 (gerçek 0,813). Yani "öğreniyor mu?" kontrolünün ölçtüğü süreklilik geçti, fakat ton ve armoni yapısı gerçeğe ulaşmadı.
- **Ezber:** E1_rulo 3/99, gerçek parçalarla aynı (3/99); besteci train rulolarını kopyalamıyor.

**Yorum:** Aşama 1 sesleştiricinin gerçek notalarla verdiği melodi (3,95) zincirde 2,00'ye düştü. Piyano kontrolü düşüşün büyük kısmının bestecinin notalarından geldiğini gösteriyor. Bu da önceki bulguyla uyumlu: darboğaz sesi çözen model değil, bu veri ve ölçekte stilden müzik üreten model.

### 4.22 Doğrulama deneyi: açık zincir mi, örtük hizalama mı? (test seti, 6–8 Aralık 2026)

Klasör: `experiments/acik_ortuk_karsilastirma/`. Ön kayıt: `on_kayit_karar_kurali.md`. Analizin okuduğu son sürümün SHA-256 özeti `00515de3…501a`; bütün değişiklikler §9'da tarihleriyle kayıtlı. Ana soru: *Az veride nota bilgisini modele vermenin iki yolu var: üretimde açıkça (zincir) ve eğitimde içeriden (örtük hizalama, MIDI-REPA). Hangisi daha iyi melodi veriyor?*

**Neden tekrarlandı:** §4.17–§4.21'deki deneylerde sonucu etkileyebilecek sorunlar bulundu. Hepsi bu deneyde düzeltildi:

| Sorun | Düzeltme |
|---|---|
| Örtük hizalama modeli (hibrit v2), sese göre ~%0,7 geride kayan nota ruloları ile eğitilmişti | v2b: zaman düzeltilmiş rulolar (`basic_pitch_roll_25fps_v2`) ile yeniden eğitim |
| v2, MIDI-REPA'nın yayımlanmış tarifinden farklıydı (BCE, MLP) | v2b MIDI-REPA tarifini izliyor (aşağıda) |
| Aşama 1 dinlemesinde gerçek kesit ile sesleştiricinin notaları aynı parçadandı; körleme bozuluyordu | Her grupta notalar bir test parçasından, "gerçek" kesit aynı stilden başka bir parçadan (mümkünse başka sanatçı) |
| Aynı kesitler farklı sayfalarda farklı puan aldı (v2: 2,55 ve 2,20) | Bütün sistemler tek sayfada, aynı gruplarda |
| Doğrulama setindeki kesitler daha önce dinlenmişti | Hiç kullanılmamış test seti, yeni tohumlar (grup n → 300 + n) |
| Melodi kopuk ya da bozuk olunca stil de anlaşılmıyordu; stil puanı melodi puanını tekrarlıyordu | Yalnızca melodi ve ses kalitesi puanlandı; her grupta önce melodi, sonra kalite soruldu |
| Eğitim miktarı | v2b, v2 ile aynı adım sayısında (140.969) |

**Sistemler** (aynı donmuş ACE-Step 1.5 VAE, 25 kare/sn, 48 kHz; aynı veri: train 3.001 parça, 202,6 saat; aynı örnekleme: 50 Euler adımı, CFG 3,0, 30 sn pencere, 5–25 sn tutulur):

| Kısa ad | Sistem | Parametre |
|---|---|---|
| v2b | Örtük hizalama: yalnızca stil koşullu DiT + MIDI-REPA | 120,2M |
| sesleştirici | Açık yol, gerçek notalarla (AS1, açık yolun üst sınırı) | 120,1M |
| zincir | Açık yol, tam: besteci (rulo difüzyonu) → sesleştirici (AS2) | 120,1M + 120,1M |
| sıfırdan | Hiç hazır bileşen kullanmayan sistem (yalnızca raporlanır) | 89,3M toplam |
| gerçek | Test parçasının orta 30 sn'sinden 20 sn | – |

**v2b'nin MIDI-REPA tarifi:** Hedef, ikili nota rulosu (yumuşak rulo > 0,3). Kayıp, negatif kosinüs benzerliği ve yalnızca nota olan karelerde hesaplanıyor. Projektör Conv1d (768 → 88, çekirdek 3), 16 bloğun 4.'sünden sonra (derinliğin %25'i; MIDI-REPA'nın seçtiği L2 katmanı, sıfırdan sayıldığı için 12 bloğun 3.'sü, yine %25). Hizalama kaybının ağırlığı 0,5; difüzyonun bütün gürültü düzeylerinde uygulanıyor.

**v2b eğitimi** (6 Aralık 20:24 – 7 Aralık 23:36):
- 140.969 adım tamamlandı. Çökme ve geri dönüş olmadı, erken durma olmadı.
- En iyi doğrulama kaybı (akış kaybı, val_flow) **1,0802**; v2'nin en iyisi 1,0871. Aynı adımlarda iki eğri neredeyse üst üste: 40.000'de 1,130 / 1,132, 80.000'de 1,091 / 1,096.
- Hizalama kaybı (ara katman ile nota rulosu arasındaki negatif kosinüs benzerliği) −0,699'a kadar indi.
- **Kısa deneme kapısı:**
  - Kapı, eğitimin erken bir sağlık kontrolü: 10 kesit üretilip Audiobox üretim kalitesi ölçülüyor; saf gürültünün puanından en az 0,5 yüksek olmalı. "2. saatten sonraki ilk doğrulamada" çalışıyordu. Bu kural v2b'yi 12.000. adımda sınadı; v2 ise 16.000. adımda sınanmıştı.
  - 12.000. adımda üretim kalitesi 5,813 ile kaldı (eşik 5,928 = gürültü 5,428 + 0,5; sessiz ya da bozuk kesit 0/10).
  - Kullanıcı kararıyla kapı v2'nin adımında (16.000) tekrar çalıştırıldı: **5,929**, eşiğin 0,001 üstünde, geçti (v2 aynı adımda 5,955).
  - Ayrıca kapı sonucu görülmeden önce, kapının eğitimi artık durdurmayacağına karar verildi.
  - Her iki değişiklik ön kayıt §9'da, gerekçesi §8'de: kalite eşiği bu erken adımlarda ayırt edici değil.

**Dinleme tasarımı (ön kayıt §4):**
- Test setinden stil başına 3, toplam 30 grup; `random.Random(97)`.
- Her grupta 5 kesit: gerçek, sesleştirici, zincir, v2b, sıfırdan.
- Kesitler 20 sn, 44,1 kHz, −20 LUFS'a eşitlendi. Harfler (V–Z) ve grup sırası `random.Random(101)` ile karıştırıldı.
- İki oturum, her birinde 15 grup.
- Ölçek 1–5, sayfada tanımlı. Melodi: 1 = takip edilebilir melodi yok … 5 = baştan sona takip edilebilir.
- Tek dinleyici (yazar).
  - Müzik eğitimi: 2 yıl gitar kursu ve gitar çalma deneyimi. Melodinin ve akorların doğru kullanılıp kullanılmadığını ayırt edebiliyor; profesyonel müzisyen değil.
  - Oturumlar: ikisi de 8 Aralık 2026'da. 1. oturum 12:32'de, 2. oturum 13:50'de bitti; arada mola verildi. Oturum süreleri kaydedilmedi (dinleme sunucusu yalnızca cevapları kaydediyor).
  - Dinleme düzeni: Çoğunlukla dizüstü bilgisayar hoparlörü, zaman zaman kulaklık. Hangi grubun hangi cihazla dinlendiği kaydedilmedi.

#### Kör dinleme sonucu (8 Aralık 2026)

Kaynak: `dinleme/sonuc_zeynep.json` (`kod/analiz.py --listener zeynep`). 30 grubun 30'u eksiksiz (eşik ≥ 24). Testler eşleştirilmiş, iki yönlü Wilcoxon (sıfır farklar düşürülür). %95 güven aralığı gruplar üzerinden bootstrap (10.000 yeniden örnekleme).

**Ortalama puanlar (1–5, 30 grup):**

| Kaynak | Melodi | Kalite |
|---|---|---|
| gerçek | 4,77 | 4,80 |
| sesleştirici (gerçek notalar) | 4,17 | 3,57 |
| **v2b (örtük hizalama)** | **2,83** | **2,60** |
| zincir | 2,13 | 1,97 |
| sıfırdan | 1,83 | 1,67 |

**Ön kayıtlı karar (melodi, Holm düzeltmesi iki hipotez üzerinden, α = 0,05, eşik ±0,5):**

| Hipotez | Fark | %95 güven aralığı | Yüksek / eşit / düşük | p | Holm p | Sonuç |
|---|---|---|---|---|---|---|
| H1 (AS1): sesleştirici − v2b | **+1,33** | [0,87, 1,77] | 24 / 3 / 3 | 0,00009 | 0,0002 | **Açık yol daha iyi** |
| H2 (AS2): zincir − v2b | **−0,70** | [−1,17, −0,17] | 5 / 5 / 20 | 0,017 | 0,017 | **Örtük hizalama daha iyi** |

**Raporlanan, karara girmeyen (keşif amaçlı, düzeltmesiz):**

| Karşılaştırma | Fark | %95 güven aralığı | Yüksek / eşit / düşük | p |
|---|---|---|---|---|
| sesleştirici − zincir, melodi | +2,03 | [1,63, 2,43] | 27 / 3 / 0 | < 0,0001 |
| v2b − sıfırdan, melodi | +1,00 | [0,50, 1,53] | 18 / 7 / 5 | 0,002 |
| zincir − sıfırdan, melodi | +0,30 | [−0,20, 0,77] | 13 / 10 / 7 | 0,25 |
| sesleştirici − v2b, kalite | +0,97 | [0,50, 1,43] | 22 / 3 / 5 | 0,001 |
| zincir − v2b, kalite | −0,63 | [−1,17, −0,07] | 7 / 4 / 19 | 0,049 |
| sesleştirici − gerçek, melodi / kalite | −0,60 / −1,23 | [−1,03, −0,17] / [−1,60, −0,87] | 4/10/16, 3/2/25 | 0,020 / < 0,0001 |
| v2b − gerçek, melodi / kalite | −1,93 / −2,20 | [−2,30, −1,53] / [−2,63, −1,77] | 1/1/28, 0/3/27 | < 0,0001 |
| zincir − gerçek, melodi / kalite | −2,63 / −2,83 | [−3,10, −2,13] / [−3,23, −2,37] | 1/2/27, 1/0/29 | < 0,0001 |
| sıfırdan − gerçek, melodi / kalite | −2,93 / −3,13 | [−3,27, −2,57] / [−3,47, −2,77] | 0/0/30, 0/0/30 | < 0,0001 |

- **Aynı puan:** 150 kesitin 99'una (%66) melodi ve kalitede aynı puan verildi. Önceki dinlemelerdeki oranlarla (%75 ve %96) karşılaştırılamaz: onlarda üç soru vardı ve üçüne de aynı puan sayıldı. Melodiyi önce sormanın etkisi bu yüzden ölçülemedi.
- **İlk deneylerle tutarlılık:** İki sonucun yönü ilk deneylerle aynı, farklar küçüldü. Aşama 1: sesleştirici − v2 +1,75 (şimdi +1,33). Aşama 2: zincir − v2 −1,25 (şimdi −0,70). Düzeltmelerden sonra da iki sonuç korundu.
- **Mutlak puanlar karşılaştırılamaz:** v2b'nin 2,83'ü önceki v2 puanlarıyla (2,55 ve 2,20) doğrudan karşılaştırılamaz. Sayfa, test seti ve karşılaştırılan sistemler farklı.

#### Nesnel ölçümler (test seti, 297 parça; karara girmez, dinlemeden sonra hesaplandı)

Kaynak: `olcumler/olcum_tablosu.md`, `olcum.json`, `nota.json` (`kod/olc.py`, `kod/nota_olc.py`).
- **Kesitler:** Her test parçası için birer kesit; parçanın kendi stili, tohum 5000 + sıra numarası.
- **Kim hangi notayı alıyor:** Sesleştirici ve "VAE tavanı" parçanın kendi notalarını alıyor, zincir bestecinin
  notalarını.
- **VAE tavanı:** Gerçek parçanın gizil kodunun doğrudan ses kodlayıcısından geçirilmesi. Ses kodlayıcısının
  ulaşabileceği en iyi sonucu gösterir.
- **v2:** Rulo düzeltmesinin etkisini görmek için eklendi.
- **Referans:** Gerçek kesitler. Tablodaki "gerçek" satırı, gerçek kesitlerin iki yarısının birbirine karşı
  ölçülmesi; yani ölçümün ulaşabileceği taban.

**Ölçümler ne ölçüyor:**

| Ölçüm | Ne ölçüyor | Nasıl okunur |
|---|---|---|
| FAD (Fréchet Audio Distance), iki sürüm: VGGish ve CLAP gömmeleriyle | Üretilen kesitlerin bütününün, gerçek kesitlerin bütününe ses özellikleri bakımından ne kadar benzediği | Düşük daha iyi |
| KAD (Kernel Audio Distance) | FAD ile aynı soru, farklı ve örnek sayısına daha az duyarlı bir hesapla | Düşük daha iyi |
| KL-PaSST | Bir ses sınıflandırıcısının (PaSST) kesitlere verdiği etiket dağılımının, gerçek kesitlerinkinden farkı | Düşük daha iyi |
| Audiobox üretim kalitesi | İnsan puanlarıyla eğitilmiş bir modelin, kesitin kayıt ve ses kalitesine verdiği tahmini puan (1–10) | Yüksek daha iyi |
| Audiobox keyif ve kullanışlılık | Aynı modelin, kesitin dinlemesi ne kadar keyifli ve ne kadar kullanışlı olduğuna dair tahmini | Yüksek daha iyi |
| Ezber işareti | Kesitin eğitim verisine şüpheli derecede benzeyip benzemediği (aşağıda) | Düşük daha iyi |

| Kaynak | FAD-VGGish ↓ | FAD-CLAP ↓ | KAD ↓ | KL-PaSST ↓ | Üretim kalitesi ↑ | Keyif ↑ | Kullanışlılık ↑ | Ezber işareti |
|---|---|---|---|---|---|---|---|---|
| gerçek (taban) | 0,679 | 0,100 | 0,5 | 0,55 | 7,75 | 7,27 | 7,67 | 9 |
| VAE tavanı | 0,620 | 0,127 | −0,6 | 0,46 | 7,81 | 7,37 | 7,73 | 8 |
| sesleştirici | 2,274 | 0,394 | 18,9 | 0,50 | 7,79 | 7,16 | 7,69 | 1 |
| zincir | 2,853 | 0,464 | 16,5 | 0,52 | 7,37 | 6,85 | 7,28 | 2 |
| **v2b** | **1,336** | **0,255** | **3,8** | **0,42** | 7,57 | 7,25 | 7,55 | 9 |
| v2 | 1,344 | 0,256 | 8,0 | 0,43 | 7,50 | 7,18 | 7,51 | 13 |
| sıfırdan | 3,746 | 0,642 | 96,6 | 0,82 | 6,90 | 5,94 | 7,06 | 55 |

- **Ezber işareti:** 297 kesitten kaçının, eğitim verisindeki en benzer pencereye olan benzerliği (CLAP gömmesiyle),
  doğrulama parçalarının %99'unun benzerliğini aştığı. KAD'nin eksi çıkabilmesi, hesabının yansız olmasından; sıfıra
  yakın değerler "fark yok" demek.

**Nota takibi:** Kesit Basic Pitch ile notalara çevrilip modele verilen notalarla karşılaştırıldı. Ölçek 25 kare/sn,
kesilen 20 sn.

| Ölçüm | Ne ölçüyor |
|---|---|
| Nota F1 | Verilen notaların başlangıçlarından kaçı, kesitte 50 ms içinde ve aynı perdede çalınıyor (kesinlik ile duyarlılığın ortalaması, 0–1) |
| Kare F1 | Aynı karşılaştırma, her 40 ms'lik karede hangi tuşların çaldığı üzerinden |
| Baskın perde uyumu | İki tarafta da nota olan karelerde, en güçlü perde sınıfının (do, re, … 12 sınıf) aynı olma oranı |
| Perde sınıfı korelasyonu | 12 perde sınıfının zaman içindeki şiddetinin iki taraf arasındaki korelasyonu |

| Kaynak | Nota F1 ↑ | Kare F1 ↑ | Baskın perde uyumu ↑ | Perde sınıfı korelasyonu ↑ |
|---|---|---|---|---|
| gerçek (ölçümün kendi tavanı) | 0,900 | 0,952 | 0,971 | 0,993 |
| VAE tavanı | 0,507 | 0,745 | 0,855 | 0,951 |
| sesleştirici | 0,510 | 0,742 | 0,837 | 0,944 |
| zincir (bestecinin notalarına karşı) | 0,466 | 0,707 | 0,826 | 0,935 |

**Nota istatistiklerinin gerçek müziğe benzerliği** (Yang ve Lerch 2020): Her kesitin notalarından yedi özet
çıkarıldı. Her özet için, sistemin kesitlerindeki dağılım ile gerçek kesitlerdeki dağılımın ne kadar üst üste bindiği
hesaplandı (örtüşme alanı; 1 = dağılımlar aynı, 0 = hiç örtüşmüyor). Gerçek satırı, gerçek kesitlerin iki yarısının
birbirine karşı örtüşmesi.

| Kaynak | Nota sayısı | Farklı perde sayısı | Perde aralığı | Ardışık notalar arası ortalama aralık | Notalar arası ortalama süre | Aynı anda çalan nota sayısı | Perde sınıfı çeşitliliği | Ortalama |
|---|---|---|---|---|---|---|---|---|
| gerçek | 0,926 | 0,933 | 0,937 | 0,937 | 0,841 | 0,940 | 0,906 | 0,917 |
| VAE tavanı | 0,675 | 0,768 | 0,855 | 0,876 | 0,680 | 0,761 | 0,923 | 0,791 |
| sesleştirici | 0,648 | 0,633 | 0,607 | 0,789 | 0,609 | 0,828 | 0,841 | 0,708 |
| zincir | 0,625 | 0,611 | 0,624 | 0,777 | 0,613 | 0,792 | 0,773 | 0,688 |
| v2b | 0,674 | 0,740 | 0,849 | 0,845 | 0,688 | 0,709 | 0,895 | 0,771 |
| v2 | 0,592 | 0,738 | 0,848 | 0,812 | 0,654 | 0,646 | 0,886 | 0,739 |
| sıfırdan | 0,762 | 0,870 | 0,758 | 0,715 | 0,458 | 0,801 | 0,901 | 0,752 |

**Ölçümler ne söylüyor:**
- **Sesleştirici notayı ses kodlayıcısının izin verdiği kadar takip ediyor.**
  - Nota F1'i 0,510, kare F1'i 0,742; VAE tavanı 0,507 ve 0,745. Yani nota takibinde sınıra dayanmış.
  - Zincir de bestecinin notalarını neredeyse aynı ölçüde takip ediyor (0,466).
  - Zincirin geride kalmasının **büyük kısmı bestecinin yazdığı notalardan** geliyor. Dayanaklar: dinlemedeki
    sesleştirici − zincir farkı (+2,03; aynı sesleştirici, yalnızca notaların kaynağı farklı) ve §4.21'deki piyano
    kontrolü (bestecinin notaları seslendirilmeden de 2,40'a karşı 4,00).
  - Ama seslendirme de etkileniyor: Aynı sesleştiricinin üretim kalitesi gerçek notalarla 7,79, bestecinin
    notalarıyla 7,37. Bu, maruz kalma yanlılığıyla (§6.1) uyumlu. Yani kaybın tamamı besteciye yazılamaz.
- **Dağılım ölçüleri, yalnızca stilden üreten sistemlerde dinlemeyle uyuşuyor; nota alan sistemlerde ayrışıyor.**
  - v2b > zincir > sıfırdan sırası FAD-VGGish, FAD-CLAP, KAD ve KL-PaSST'de dinlemeyle aynı.
  - Sesleştirici ise dinlemede hem melodide (4,17'ye karşı 2,83) hem kalitede (3,57'ye karşı 2,60) v2b'nin önünde,
    ama dört dağılım ölçüsünde de v2b'nin gerisinde. KAD'de zincirin bile gerisinde (18,9'a karşı 16,5).
  - Yani ayrışma yalnızca melodide değil, kalitede de var. Sesleştiricinin çıktıları gerçek kesitlerden dağılım olarak
    uzak, ama dinleyiciye daha iyi geliyor. Aynı notalarla VAE tavanı tabana yakın (FAD-VGGish 0,620). Bu uzaklığın
    nedeni (tını, örnekleme ayarı, stil koşulu) bu deneyde incelenmedi.
  - Aynı desen doğrulama setindeki ölçümde de vardı (FAD-CLAP: sesleştirici 0,389, v2 0,331; §4.21).
  - Sonuç: Bu çalışmada melodi sorusunun cevabını dağılım ölçüleri değil, dinleme veriyor. Ölçülerin "melodiyi
    ölçmediği" doğrudan gösterilmedi; gösterilen, nota alan sistemleri dinleyiciden farklı sıraladıkları.
- **Nota istatistiklerinin benzerliği de melodinin iyiliğini göstermiyor.** Sıfırdan sistem dinlemede en kötü (1,83),
  ama ortalama örtüşmesi (0,752) sesleştiricininkinden (0,708) yüksek. Bu özetler nota sayısı, perde aralığı gibi
  sayıları eşliyor; notaların takip edilebilir bir melodi kurup kurmadığını değil.
- **Ses kalitesi:**
  - Üretilen dört sistemin Audiobox üretim kalitesi sırası (sesleştirici 7,79 > v2b 7,57 > zincir 7,37 > sıfırdan
    6,90), dinlemedeki kalite sırasıyla aynı. Ancak dört sistemde aynı sıranın tesadüfen çıkma olasılığı 1/24 ≈ %4;
    bu zayıf bir kanıt.
  - Bu ölçü gerçek müziği ayırt etmiyor: Sesleştirici (7,79) gerçeğin (7,75) üstünde. Dinleyici ise gerçeği açık
    farkla öne koydu (kalite 4,80'e karşı 3,57; 30 grubun 25'inde).
- **Rulo düzeltmesinin etkisi (v2 → v2b) küçük.** FAD neredeyse aynı (1,344 → 1,336; 0,256 → 0,255). KAD (8,0 → 3,8)
  ve nota istatistiklerinin ortalama örtüşmesi (0,739 → 0,771) iyileşti. Tek tohumla bunun tohum varyansından büyük
  olup olmadığı bilinmiyor.
- **Sıfırdan sistemde ezber işareti:** 297 kesitin 55'i; gerçek kesitlerde 9, v2b'de 9. Sıfırdan sistemin
  kesitlerinin bir kısmı, CLAP gömmesinde eğitim verisine alışılmadık derecede yakın. Bu bir işaret, kanıt değil: CLAP
  benzerliği tını ve doku benzerliğini de yakalar. Ezber iddiası için kesitlerin eşleştiği eğitim parçalarıyla
  dinlenerek kontrol edilmesi gerekir.

**Ana soruya cevap:**
- Cevap, notaların nereden geldiğine bağlı.
- **Doğru notalar elde varsa,** onları üretimde açıkça vermek melodiyi örtük hizalamadan belirgin biçimde iyileştiriyor (H1: +1,33).
  - Sesleştirici notaları ses kodlayıcısının tavanında takip ediyor.
  - Melodisi gerçek müziğe en çok yaklaşan sistem bu (4,17'ye karşı 4,77).
- **Notaları da model yazmak zorundaysa,** bu veri ölçeğinde zincir örtük hizalamanın gerisinde kalıyor (H2: −0,70).
  - Kaybın büyük kısmı sembolik bestecide; bir kısmı da sesleştiricinin kusurlu rulolarla çalışmasında (Audiobox üretim kalitesi 7,79'dan 7,37'ye).
  - v2b, sıfırdan sisteme göre melodide anlamlı biçimde önde (+1,00; keşif amaçlı, düzeltmesiz p = 0,002). Zincirin sıfırdan sisteme farkı gösterilemedi (+0,30).
  - Dikkat: v2b ile sıfırdan sistem arasında nota hizalaması dışında da çok fark var: hazır VAE, 48 kHz, DiT ve sürekli gizil uzay. Bu fark hizalamanın etkisi olarak okunamaz. Bu deneyde hizalamasız eş bir sistem yok.
- **Pratik sonuç:**
  - 200 saatlik veride üretimde nota girdisi kullanılamıyorsa, MIDI-REPA tipi örtük hizalama, bu tasarımdaki açık zincirden daha iyi bir yol.
  - Açık yolun potansiyeli (H1) ancak daha iyi bir sembolik besteciyle açığa çıkar. Örnekler: büyük sembolik veriyle eğitilmiş ya da ince ayarlanmış bir besteci, ya da kusurlu rulolara dayanıklı eğitilmiş bir sesleştirici.

## 5. Tartışma (taslak)

### 5.1 Sıfırdan sistem (ilk taslak)

- **Token temsili ve renderer:** RVQ ×4 melodiyi korudu, renderer zamansal detayı geri getirdi. İlk taslakta ses kalitesinin asıl sınırı Griffin-Lim'di; sonra yerine Vocos kullanıldı (§3.1). Çok sesli müzikte kaybolan sesler (B3) sınır olarak kaldı.
- **Transformer token dizisini modelliyor ama koşullara uymuyor (ilk eğitim):** Etiketler stile özgü bilgi taşımıyor; sonraki eğitimlerde yalnızca stil etiketine geçildi (§4.7). Üretim, eğitim setinde baskın olan jazz/lofi bölgesine çöküyor ve gerçeğe göre daha az çeşitli kod kullanıyor.
- **Kulakla:** Üretimler gerçek parçalardan kolayca ayırt edildi (30'da 27) ve düşük müzikalite aldı (1,6–2,0'a karşı 4,4). Dinleyicinin tarif ettiği sorun kısa döngüler değil; uğultu, gürültü, seyrek vuruşlar ve sessizlik, yani müzikal yapının hiç kurulamaması.
- **Olası nedenler** (sonraki deneylerde sınandı, §4.6–§4.14; bkz. `docs/quality_issues_and_fixes.md`, Ç7–Ç9):
  - Gürültülü Jamendo etiketleri.
  - Yüksek etiket düşürme oranı.
  - Küçük veri setinde ezberleme.
  - Seviye 0 token'larının stili zayıf taşıması.

### 5.2 Karşılaştırma noktası: büyük hazır model ve LoRA ince ayarı

*8 Aralık 2026'da eklendi. Ayrıntılar: Ek A ve §4.15. Buradaki puanlar kendi dinlemelerine aittir; §4.22'nin
puanlarıyla aynı tabloya konmaz (farklı sayfa, farklı set, farklı sorular).*

Bu çalışmanın sistemleri 3.001 parçalık (202,6 saat) veriyle rastgele başlangıçtan eğitildi. Akla gelen ilk
alternatif, büyük veriyle önceden eğitilmiş hazır bir müzik modelini kullanmak ve onu kendi verimize ince ayarla
uyarlamaktır. Bu yolu ACE-Step 1.5 turbo ile, ana deneyden önce, üç ön kayıtlı kör dinlemeyle denedik.

- **Büyük ön eğitimle aradaki mesafe büyük.** İnce ayarsız ACE-Step, kendi dinlemesinde sıfırdan sistemden melodi,
  kalite ve stilde 2,0 ile 2,3 puan arasında önde çıktı (20 grup, p ≤ 0,0003). Stilde gerçek müzikten ayırt
  edilemedi (p = 0,19).
- **LoRA ile verimize uyarlamak kulakta kazanç getirmedi.**
  - İlk ayar (LoRA v1) modeli bozdu: stil −1,75, Holm p = 0,0008.
  - Yarım güçteki LoRA (v2) bozulmayı giderdi. İnce ayarsız modele göre stilde +0,45 önde, ama fark anlamlı değil
    (Holm p = 0,28).
  - Bütün eğitim verisiyle (v3, 50 saat, v2'nin verisinin yaklaşık 15 katı) de kazanç olmadı. v2'ye göre stilde
    −0,05; ince ayarsız modele göre +0,40 (Holm p = 0,44).
  - Daha fazla veri kaybı ve KAD'ı iyileştirdi, ama dinleyicinin duyduğu bir fark yaratmadı.

**Bu bulgular ana soruyu nasıl çerçeveliyor:**
- Büyük bir hazır model, bu ölçekte sıfırdan eğitilen her sistemden belirgin biçimde daha iyi müzik üretiyor.
  Ama bu üstünlük başkasının ön eğitim verisinden ve hesap bütçesinden geliyor.
  - Bu verinin içeriği bilinmiyor ve bizim veri kaynağımızla (FMA) örtüşüyor olabilir.
  - Kendi verimizle yapılan uyarlama ise kulakta bir şey eklemedi.
- Yani "hazır modeli ince ayarla" yolu, az veriyle melodi kurma sorusunu çözmüyor; soruyu başka birinin ön eğitimine
  devrediyor.
- Bu çalışmanın sorusu, ön eğitime dayanmadan, yalnızca kendi verisiyle eğitilen bir sistemde melodinin nasıl elde
  edileceği. Bu soru, hazır bir modelin varlığından bağımsız olarak açık kalıyor.
  - Bu soruda örtük hizalama (v2b), sıfırdan sisteme göre melodide anlamlı biçimde önde olan tek tam üretici oldu (keşif amaçlı karşılaştırma; fark hizalamanın etkisi olarak okunamaz, §4.22).
  - Açık yolun üst sınırı (gerçek notalarla sesleştirici) ise gerçek müziğe en çok yaklaşan sistemdi (§4.22).
- **Hazır bileşen sınırı:** Bu sistemler de tamamen hazır bileşensiz değil. Ses VAE'si ACE-Step'ten alınıp donduruldu
  (§6.1). Ancak müziği üreten bütün ağlar (DiT'ler ve besteci) bizim verimizle rastgele başlangıçtan eğitildi.

## 6. Sınırlılıklar

*8 Aralık 2026'da ana deneye (§4.22) göre yeniden yazıldı. Kaynak: ön kayıt §8 ve deney sonuçları.*

### 6.1 Ana deney: açık zincir ve örtük hizalama (§4.22)

**Dinleme:**
- **Tek dinleyici, aynı zamanda araştırmacı.** Dinleyici hipotezleri ve ilk deneylerin sonuçlarını biliyordu.
  - Hafifletenler: kesitler kördü (harfler ve grup sırası karışık), karar kuralı ve eşikler eğitimden önce yazıldı ve SHA-256 ile sabitlendi.
  - Yine de sonuçlar bir kişinin yargısı. Genelleme için bağımsız dinleyicilerle tekrar gerekiyor.
- **Dinleme cihazı standart değil.** Dinleme çoğunlukla dizüstü bilgisayar hoparlöründen, zaman zaman kulaklıkla yapıldı; hangi grubun hangi cihazla dinlendiği kaydedilmedi. Dizüstü hoparlörleri alçak frekansları zayıf verir ve bazı kusurları (uğultu, hafif gürültü) gizleyebilir. Bu en çok ses kalitesi puanlarını etkileyebilir; orta frekanslarda çalınan melodiyi daha az etkiler. Hipotez testleri grup içi karşılaştırma olduğundan, bir grup baştan sona aynı cihazla dinlendiyse cihaz o gruptaki beş kesiti aynı biçimde etkiler. Gruplar arası cihaz değişimi sonuçlara gürültü ekler. Literatürde önerilen düzen, sessiz bir ortamda kaliteli kulaklıktır; tekrar deneylerinde cihaz sabitlenmeli ve kaydedilmeli.
  - Dinleyicinin müzik eğitimi sınırlı (2 yıl gitar). Uzman müzisyenler melodi kusurlarını daha ince ayırt edebilir; sonuçlar uzman olmayan ama müzik deneyimi olan bir dinleyicinin yargısı olarak okunmalı.
- **Sıfırdan sistem duyarak ayırt edilebilir.** 22,05 kHz örnekleme ve farklı tını nedeniyle bu sistemde körleme tam sağlanamıyor. Bu sistem ana hipotezlere girmiyor, yalnızca raporlanıyor.
- **Melodi ve kalite puanları birlikte hareket ediyor.** 150 kesitin 99'unda (%66) iki soruya aynı puan verildi. Melodiyi önce sormanın bunu ne kadar azalttığı bilinmiyor (önceki dinlemeler üç soruluydu, oranlar karşılaştırılamaz). Kalitesi düşük bir kesitin melodisi de düşük puanlanmış olabilir. Bu, H2'yi de etkileyebilir: zincirin kalitesi de v2b'den düşük (1,97'ye karşı 2,60).
- **Ölçek sıralı ve kaba.** 1–5 puanlar aralıklı ölçek gibi ortalanıyor. Karar testi (Wilcoxon) sıralama tabanlı olduğu için bundan etkilenmiyor, ama ortalama farklar yaklaşık okunmalı.
- **H2'nin etki büyüklüğü belirsiz.** Fark −0,70, ama %95 güven aralığı [−1,17, −0,17]. Yani zincirin geride kaldığı açık, ne kadar geride kaldığı değil. H1'in aralığı ise [0,87, 1,77] ile net.

**Eğitim ve sistemler:**
- **Her sistem tek tohumla, bir kez eğitildi.** Eğitimden eğitime değişkenlik ölçülmedi. Özellikle v2 ile v2b arasındaki küçük farkların (KAD 8,0'a karşı 3,8; nota istatistiklerinin ortalama örtüşmesi 0,739'a karşı 0,771) tohum varyansından büyük olup olmadığı bilinmiyor.
- **Karşılaştırılan sistemler arasında kalan farklar:**
  - Zincir iki modelden oluşuyor (2 × 120M), yani daha fazla kapasiteye ve eğitim süresine sahip. Bu fark zincirin lehine; zincir buna rağmen geride kaldı.
  - Koşul bırakma oranları farklı. Eğitimde koşul rastgele boş bırakılıyor (üretimde koşulun etkisini artırmak için); sesleştirici iki koşulla (stil ve notalar) eğitildiği için bu oranlar zorunlu olarak farklı.
  - AS1'de sesleştiriciye gerçek notalar veriliyor. Bu, sorunun tanımı gereği açık yolun üst sınırı; önde olması beklenen bir sonuçtu. Asıl bilgi veren karşılaştırma AS2.
- **Zincirde maruz kalma yanlılığı (exposure bias).** Sesleştirici yalnızca gerçek rulolarla eğitildi; üretimde ise bestecinin kusurlu rulolarını alıyor. Literatürdeki çare, sesleştiriciyi kusurlu rulolarla da eğitmek. Bu uygulanmadı; zincirin sonucu bu çare olmadan elde edildi.
- **Besteci tek bir tasarım.** Zincirin sonucu bu bestecinin (rulo difüzyonu, 120M, aynı 3.001 parça) kalitesine bağlı. Daha büyük sembolik veriyle eğitilmiş ya da hazır bir sembolik modelden ince ayarlanmış bir besteci farklı sonuç verebilir. H2 "açık yol, örtük hizalamadan kötüdür" demiyor; "bu veri ölçeğinde, bu besteciyle kötüdür" diyor.
- **Kısa deneme kapısı v2b için değiştirildi.** 2. saat kapısı v2b'yi v2'den 4.000 adım erken sınadı; v2b orada kaldı (Audiobox üretim kalitesi 5,813, eşik 5,928). Kapı kullanıcı kararıyla v2'nin adımında tekrarlandı ve geçildi (5,929). Kapı sonucu görülmeden önce de kapının eğitimi durdurmayacağına karar verildi. İki değişiklik de ön kayıt §9'da. Kalite eşiği bu erken adımlarda ayırt edici değildi.

**Veri ve hazır bileşenler:**
- **Hazır bileşenler.** Ses VAE'si (ACE-Step 1.5) ve nota etiketleyicisi (Basic Pitch) önceden eğitilmiş ve donmuş. Müziği üreten üç model (v2b, sesleştirici, besteci) rastgele başlangıçtan eğitildi, ama sistemler bütünüyle "sıfırdan" değil.
- **Notalar transkripsiyon etiketleri.** Notalar miks kayıtlardan Basic Pitch ile otomatik çıkarıldı, temiz MIDI değil. Hem sesleştiricinin girdisi hem MIDI-REPA'nın hedefi bu hataları taşıyor. MIDI-REPA'nın yayımlanmış en iyi sonucu başka bir çıkarıcıyla (MuScriptor) alınmış; burada iki yolun aynı notalarla beslenmesi için Basic Pitch kullanıldı.
- **Veri boyutu.** 202,6 saat; MIDI-REPA'nın kullandığı verinin (~3.161 saat) yaklaşık 1/15'i. Örtük hizalamanın daha büyük veride nasıl davrandığı bu deneyden çıkarılamaz.
- **Kesitler kısa.** Değerlendirme, parçaların orta 30 sn'sinden tutulan 20 sn'lik kesitlerle yapıldı. Uzun yapı (bölüm, tekrar) ölçülmedi.

**Nesnel ölçümler:**
- **Dağılım ölçüleri nota alan sistemleri dinleyiciden farklı sıralıyor.** FAD, KAD ve KL-PaSST'de en iyi sistem
  v2b, ama dinlemede sesleştirici hem melodide hem kalitede açık ara önde. Nota istatistiklerinin gerçek müziğe
  benzerliği de sıfırdan sistemi sesleştiricinin üstünde gösteriyor. Bu ölçüler raporlanıyor, ama melodi sorusunun
  cevabı yalnızca dinlemeden geliyor.
- **Ölçümlerin kendi tavanları var.**
  - Nota F1, ses kodlayıcısının tavanıyla (0,507) sınırlı.
  - Gerçek kesitin kendi notalarına karşı nota F1'i bile 0,900. Bunun nedeni, nota çıkarıcının aynı sesi iki ayrı
    yoldan okuması (20 sn'lik kesitten ve parçanın tamamından).
- **297 kesitle FAD yanlı.** FAD örnek sayısına bağlı. Değerler tablo içinde karşılaştırılabilir, başka makalelerdeki
  FAD değerleriyle doğrudan karşılaştırılamaz.

### 6.2 Sıfırdan sistem (yalnızca motivasyon, §2–§4.14)

- **İlk dinlemeler küçük.** Koşul başına 10 kesitle yalnızca büyük farklar anlamlı çıkar.
- **Ezber işareti.** Test setinde sıfırdan sistemin 297 kesitinin 55'i, eğitim verisine doğrulama parçalarının %99'undan daha yakın (gerçek kesitlerde 9). Sistemin bir kısmı az veride ezbere kaymış olabilir; dinlenerek doğrulanmalı.
- **Tek tohum.** Bütün eğitimler tohum 0 ile bir kez yapıldı.

## Ek A: Hazır model (ACE-Step 1.5) ve LoRA ince ayarı

*8 Aralık 2026'da §4.15'ten derlendi. Klasör: `experiments/hazir_model_pilotu/`. Bu ek ana sorunun parçası değil;
§5.2'deki karşılaştırma noktasının dayanağı.*

**Soru:** Büyük veriyle önceden eğitilmiş bir müzik modeli, kendi verimizle LoRA ile ince ayarlanınca verimizin
stillerinde daha iyi müzik üretir mi?

**Ortak kurulum:**
- **Model:** ACE-Step 1.5 turbo DiT. 8 adım, shift 3, 30 sn, enstrümantal; söz/meta dil modeli kullanılmadı.
- **İstemler:** Doğrulama parçalarının etiketlerinden kurulan metinler.
- **Dinleme:** Her deney kendi ön kayıtlı kör dinlemesi; 20 grup, puanlar 1–5. Testler eşleştirilmiş Wilcoxon, Holm
  düzeltmesi. Tek dinleyici (yazar).

**Üç deney:**

| | LoRA v1 | LoRA v2 | LoRA v3 |
|---|---|---|---|
| Ön kayıt (SHA-256) | `7eb6edd9…` | `aa29fa61…` | `04203d36…` |
| Veri | Stil başına 20 parça, 60 sn, 3,3 sa | v1 ile aynı | Bütün train, 3.001 parça, 60 sn, 50 sa |
| Rank / alpha | 64 / 128 | 64 / 64 | 64 / 64 |
| Eğitim | 100 epoch, lr 1e-4 | Sabit gürültüyle ölçülen doğrulama kaybıyla erken durdurma | v2 ayarları, 20 epoch |
| Aday seçimi | – | 12 aday (epoch × güç), dinlemesiz Audiobox üretim kalitesiyle sıralama; en iyi 2'si dinlemeye | Yarım güç (0,5) |
| Karşılaştırma | ince ayarsız, sıfırdan, gerçek | ince ayarsız, gerçek | v2, ince ayarsız, gerçek |

**Sonuçlar (her biri kendi dinlemesinde; ortalama puanlar):**

| Deney | Koşul | Melodi | Kalite | Stil |
|---|---|---|---|---|
| v1 | gerçek | 4,70 | 4,75 | 4,65 |
| | ince ayarsız ACE-Step | 4,15 | 4,15 | 4,35 |
| | LoRA v1 | 2,45 | 2,45 | 2,60 |
| | sıfırdan | 2,10 | 1,90 | 2,10 |
| v2 | gerçek | – | 4,75 | 4,60 |
| | LoRA v2, ep100, yarım güç | – | 4,00 | 4,00 |
| | LoRA v2, ep25, yarım güç | – | 3,70 | 3,75 |
| | ince ayarsız ACE-Step | – | 3,55 | 3,55 |
| v3 | gerçek | – | 4,50 | 4,25 |
| | LoRA v3 | – | 3,85 | 3,85 |
| | LoRA v2 | – | 3,75 | 3,90 |
| | ince ayarsız ACE-Step | – | 3,35 | 3,45 |

Aynı koşulun farklı dinlemelerdeki puanları da birbirinden farklı (örneğin ince ayarsız ACE-Step'in kalitesi 4,15, 3,55
ve 3,35). Bu bağlam etkisi nedeniyle karşılaştırmalar yalnızca her dinlemenin kendi içinde yapılır.

**Kararlar:**
- **v1, Bozulma.** LoRA stilde −1,75 düşük (20 grubun 17'sinde), Holm p = 0,0008; kalite −1,70. Kalite koruması
  geçmedi.
  - Neden: Side-Step'in "fixed" modu base/SFT modeller için; damıtılmış turbo modele uymuyor. Ayrıca adaptör çok
    güçlüydü: aynı adaptör yarım güçte bozulmuyor.
  - Aynı dinlemede ince ayarsız ACE-Step, sıfırdan sistemden üç soruda da 2,0 ile 2,3 puan arasında önde
    (p ≤ 0,0003). Stilde gerçek müzikten ayırt edilemedi (p = 0,19).
- **v2, Fark gösterilemedi.** En iyi aday ince ayarsız modele göre stilde +0,45 (8 grupta yüksek, 3 grupta düşük),
  Holm p = 0,28. Bozulma giderildi, ezber görülmedi.
- **v3, Tam veri kazanç getirmedi.**
  - v3, ince ayarsız modele göre stilde +0,40 (Holm p = 0,44); v2'ye göre −0,05 (20 grubun 13'ünde eşit).
  - v2'nin ince ayarsız modele üstünlüğü yeni istemlerde neredeyse aynı büyüklükte tekrarlandı (stil +0,45,
    kalite +0,40), ama yine anlamlı değil.

**Otomatik ölçüler ve kulak:**
- Audiobox üretim kalitesi, önceden puanlanmış 80 kesitte kulakla uyuştu (ρ = 0,42, p = 0,0001); adayları seçmede kullanıldı.
- KAD (gerçek kesitlere dağılım uzaklığı), bozuk ama veriye yaklaşmış LoRA v1'i "daha yakın" buldu, bu yüzden aday sıralamasında kullanılmadı.
- v3'te 15 kat veri, doğrulama kaybını (0,7382'den 0,7245'e) ve KAD'ı (81,9'dan 75,7'ye) iyileştirdi; üretim kalitesi aynı kaldı
  (8,19 ve 8,21). Kulakta fark çıkmadı.

**Sınırlılıklar:**
- **Ön eğitim verisi bilinmiyor.** ACE-Step'in ön eğitim verisi FMA içeriyor olabilir; bu durumda "hazır model
  verimizin stillerinde iyi" bulgusu kısmen ezberden gelebilir.
- **Ayarlar sınırlı.** Yalnızca turbo model ve tek bir LoRA kurulumu (rank 64) denendi.
- **Kalite farkı kısmen örnekleme hızından.** Sıfırdan sistem 22,05 kHz, ACE-Step 48 kHz üretiyor; kalite farkının
  bir kısmı bundan geliyor.
- **Arayüz tercihi.** Arayüzde varsayılan LoRA v2 seçildi. Bu bir ürün tercihi; makalede v2'nin ince ayarsız modele
  üstünlüğü iddia edilmiyor.

## Ek B: Sonuçları yeniden üretme

```
python src/eval/transformer_diagnostics.py                       # 4.2 ve 4.3
python src/eval/transformer_diagnostics.py --checkpoint experiments/transformer_style10/checkpoints/best.pt   # 4.7
python src/eval/transformer_diagnostics.py --checkpoint experiments/transformer_main/checkpoints/best.pt --parts audio   # 4.7, transformer_main ses ölçümleri
python src/eval/sampling_sweep.py                                # 4.4
python src/eval/make_blind_listening.py                          # 4.5 dinleme seti
python src/eval/review_blind_listening.py --ratings ... --key-dir ... --listener ...
python src/eval/harmonic_percussive.py --config experiments/harmonik_vurmali_olcum_transformer_main/config.yaml   # 4.6 ölçüm
python src/eval/review_harmonic_listening.py --config experiments/harmonik_vurmali_olcum_transformer_main/config.yaml --ratings experiments/harmonik_vurmali_olcum_transformer_main/dinleme/melodi_vurus_zeynep.csv --listener zeynep   # 4.6 dinleme
python src/eval/export_metrics.py                                # eğitim eğrileri (experiments/<koşu>/curves/) ve results/*_run_summary.csv
```

## Kaynakça: iki aşamalı zincir (4 Aralık 2026'da doğrulandı)

Künyeler yayıncının, DBLP'nin ya da konferans sitesinin sayfasıyla karşılaştırıldı. Hepsinin tam metni ücretsiz erişilebilir.

| Kısa ad | Künye | DOI / kalıcı bağlantı | Açık tam metin | Ne için atıf |
|---|---|---|---|---|
| Wave2Midi2Wave | Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C.-Z. A., Dieleman, S., Elsen, E., Engel, J., Eck, D. (2019). *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset.* ICLR 2019 (sözlü sunum). | DOI yok (ICLR DOI vermiyor). arXiv:1810.12247, DOI 10.48550/arXiv.1810.12247 | https://arxiv.org/abs/1810.12247 | Nota → ses iki aşamalı ayrıştırma |
| Polyffusion | Min, L., Jiang, J., Xia, G., Zhao, J. (2023). *Polyffusion: A Diffusion Model for Polyphonic Score Generation with Internal and External Controls.* ISMIR 2023, s. 231–238. | **10.5281/zenodo.10265265** | https://archives.ismir.net/ismir2023/paper/000026.pdf | Piyano rulosu difüzyonu; 12 ton transpozisyon |
| Fine-Grained Guidance (FGG) | Zhu, T., Liu, H., Wang, Z., Jiang, Z., Zheng, Z. (2025). *Efficient Fine-Grained Guidance for Diffusion Model Based Symbolic Music Generation.* ICML 2025, PMLR 267:79938–79962. | DOI yok (PMLR DOI vermiyor). https://proceedings.mlr.press/v267/zhu25m.html, arXiv:2410.08435 | https://arxiv.org/abs/2410.08435 | Rulo difüzyonu; parçaları 12 tonun hepsine transpoze etme |
| DiT | Peebles, W., Xie, S. (2023). *Scalable Diffusion Models with Transformers.* ICCV 2023, s. 4195–4205. | **10.1109/ICCV51070.2023.00387** | https://openaccess.thecvf.com/content/ICCV2023/papers/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.pdf | Model gövdesi |
| Rectified flow | Liu, X., Gong, C., Liu, Q. (2023). *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023 (sözlü sunum, ilk %25). | DOI yok (ICLR). arXiv:2209.03003 | https://arxiv.org/abs/2209.03003 | Eğitim amacı (flow) |
| Basic Pitch | Bittner, R. M., Bosch, J. J., Rubinstein, D., Meseguer-Brocal, G., Ewert, S. (2022). *A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation.* ICASSP 2022. | arXiv DOI 10.48550/arXiv.2203.09893. IEEE DOI'si bu aramada doğrulanmadı; makaleye yazmadan önce IEEE Xplore'dan alınacak | https://arxiv.org/abs/2203.09893 | Nota rulosu çıkarıcı |
| **Maman ve ark. (TASLP)** | Maman, B., Zeitler, J., Müller, M., Bermano, A. H. (2025). *Multi-Aspect Conditioning for Diffusion-Based Music Synthesis: Enhancing Realism and Acoustic Control.* IEEE/ACM Transactions on Audio, Speech and Language Processing, 33, 68–81. | **10.1109/TASLP.2024.3507553** (makalenin PDF'inde basılı) | https://www.audiolabs-erlangen.de/content/05_fau/professor/00_mueller/03_publications/2025_MamanZMB_DiffusionMusic_TASLP_ePrint.pdf | **Aşama 1'in dergi karşılığı:** piyano rulosu koşullu difüzyon sesleştirici, otomatik transkripsiyonla gerçek kayıtlardan eğitim, transkripsiyon F1 ile nota takibi ölçümü |
| Music ControlNet | Wu, S.-L., Donahue, C., Watanabe, S., Bryan, N. J. (2024). *Music ControlNet: Multiple Time-Varying Controls for Music Generation.* IEEE/ACM TASLP, 32. | 10.1109/TASLP.2024.3399026 (IEEE Xplore 10536191'e yönleniyor; sayfa içeriği okunamadı, cilt ve sayfa IEEE'den teyit edilecek) | https://arxiv.org/abs/2311.07069 | Sesten çıkarılan zamana bağlı melodi koşuluyla ses üretimi |

**Not:** FGG sohbette yanlışlıkla "Huang ve ark., 2024" diye anılmıştı; doğrusu Zhu ve ark., ICML 2025.

**Maman ve ark. (2025) ile Aşama 1 ve 2'nin karşılaştırması** (makalenin PDF'inden okundu):
- **Benzerlikler:**
  - Mel spektrogram üzerinde DDPM; T5 ya da U-Net gövdesi.
  - Koşul, MIDI benzeri piyano rulosu ve "versiyon" kimliği. Bizde bunun karşılığı stil etiketi.
  - Gerçek, ayıklanmamış kayıtlar otomatik transkripsiyonla eğitiliyor.
  - Veri 58 saat (197 klasik performans).
  - Nota takibi transkripsiyon F1 ile ölçülüyor: nota F1 yaklaşık %65–67. Bizim kare F1 0,750 değerimizle doğrudan karşılaştırılamaz, çünkü ölçüler farklı.
- **Augmentation:** Sesleştirici tarafında ±2 yarım ses perde kaydırma. Yazarlara göre daha geniş aralıklar fayda getirmemiş. Bu, ses tarafı için bir sonuç; bestecinin sembolik verisindeki 12 ton transpozisyonuyla çelişmez.
- **Eksik:** Nota takibini dinleme testiyle ölçmüyorlar ve bunu gelecek çalışma olarak bırakıyorlar. Bizim Aşama 1 dinlemesi bu boşluğa denk geliyor.
- **Kapsam dışı:** İki aşamalı besteleme (sembolik üretici → sesleştirici) yapmıyorlar.
