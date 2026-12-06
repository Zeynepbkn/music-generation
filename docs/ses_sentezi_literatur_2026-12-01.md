# Müzik sesi üretimi 2024–2026: literatür ve projenin darboğazı

Tarih: 1 Aralık 2026.

**Kapsam:**
- Hedefli tarama, sistematik derleme değildir.
- Bazı kaynaklar hakemsiz arXiv ön baskılarıdır. Sayılar makale özetlerinden ve arama özetlerinden alındı; karar vermeden önce tam metinden doğrulanmalı.
- Önceki not `melodik_uretim_literatur_2026-11-19.md`; bu not onu tekrarlamaz, üzerine ekler.

## 1. Projede şu ana kadar ne kanıtlandı?

| Bulgu | Kaynak | Ne gösteriyor |
|---|---|---|
| Gerçek token → renderer → Vocos: melodi 4,50 | `transformer_style10_ton_kaydirma/melodi_teshis` | Çözücü zinciri melodiyi taşıyabiliyor |
| Seviye merdiveni: yalnızca 0. seviye üretilince 2,15; 0–1 gerçek verilince 3,10 | `seviye_merdiveni_testi_transformer_style10` | Kayıp, modelin kaba (besteleme) seviyesini üretmesinde |
| CFG/top-k, sıcaklık, ince seviye modeli, kroma adaptörü, nota rehberi, ton kaydırma | ilgili deney klasörleri | Hiçbiri kulakta anlamlı kazanç vermedi |
| Hibrit: güçlü hazır VAE + kendi DiT'imiz. KAD 162,9 → 28,6, ama melodi 1,60 (sıfırdan model 1,90) | `hibrit_gizil_pilotu` | Ses temsili değiştirilince doku düzeldi, müzik düzelmedi |

**Çıkarım:**
- Son satır en güçlü kanıt. Çözücü olarak hazır ve iyi bir VAE kullanıldığında da üretici model müzikal yapı (melodi, armoni, cümle) öğrenemedi.
- Darboğaz, üretici modelin ölçeği ve öğrenme sinyali.
- Tek dinleyici ve 20 grup var. Bu sonuç "hiç öğrenemez" değil, "bu ölçekte öğrenemedi" demektir.

## 2. Ölçek karşılaştırması

| Sistem | Veri | Üretici model | Eğitim | Kaynak |
|---|---|---|---|---|
| **Bu proje, sıfırdan** | 202,6 sa (3.001 parça) | ~43M Transformer | 100k adım, tek GPU | — |
| **Bu proje, hibrit** | aynı | 40,9M DiT | **34k adım (~2 sa) sonra çöktü** | — |
| SSM text-to-music (Lee vd., 2026) | ~457 sa, CC lisanslı Jamendo | ~300M (MusicGen-small düzeyi) | tek RTX 3090 | arXiv 2601.14786 |
| ICME 2026 ATTM yarışması | 3.777 sa MTG-Jamendo (CC), sıfırdan eğitim zorunlu | FluxAudio-S 120M taban; verimlilik kolu ≤500M | ör. UT-AIST: 600k adım | arXiv 2605.21538, 2607.01669 |
| MusicGen | 20.000 sa | 300M–3,3B | çoklu GPU | Copet vd., 2023 |
| Stable Audio Open | ~486 bin kayıt | 1,06B DiT | çoklu GPU | arXiv 2407.14358 |
| ACE-Step 1.5 | >27M örnek, ön eğitimde ~20M | büyük DiT + LM planlayıcı | endüstriyel | arXiv 2602.00744 |

**Okuma:**
- Akademik olarak "sıfırdan ama işe yarayan" en küçük örnekler bizden belirgin biçimde büyük:
  - Veri: ~2–19 kat.
  - Üretici model: ~3–7 kat.
  - Eğitim adımı: hibritte ~18 kat (34k'ya karşı 600k).
- Koşul sinyali de zayıf. Bizde 10 sınıflı stil etiketi var; onlarda serbest metin açıklaması.
- Bu farkların her biri tek başına başarısızlığı açıklamaya yetmez. Birlikte, mevcut kurulumun literatürde çalıştığı gösterilmiş en küçük bölgenin altında kaldığını gösteriyor.

## 3. Son iki yılda ses üretimi nasıl yapılıyor?

### Ortak iskelet

1. **Ses sıkıştırıcı:**
   - Sürekli gizil (VAE) ya da kesikli token (RVQ codec).
   - Ses kalitesini çoğunlukla bu bileşen belirler.
   - Bizde hibrit pilot bu katmanı çözdü.
2. **Üretici model, gizil/token uzayında.** İki ana aile var:
   - **Otoregresif (AR) token modeli:** MusicGen ailesi, bizim sıfırdan Transformer'ımız.
   - **Diffusion / flow matching DiT:** Stable Audio, DiffRhythm, ACE-Step, bizim hibrit DiT'imiz.
   - Tal, Kreuk ve Adi'nin kontrollü karşılaştırması (TMLR 2025, arXiv 2506.08570) iki aileyi aynı veri ve gizil uzayla sıfırdan eğitti.
   - Sonuç: AR, algısal kalitede ve zamana bağlı kontrolü izlemede hafif önde; flow matching daha hızlı ve düzenlemede daha esnek. Fark küçük.
   - **Aile seçimi asıl darboğaz değil.**
3. **Koşullama:**
   - Metin kodlayıcı (T5/CLAP/LLM) ile ayrıntılı açıklamalar.
   - Büyük sistemlerde ayrıca melodi/akor/ritim gibi zamana hizalı kontroller.
4. **Planlama katmanı (2025'te yaygınlaştı):**
   - ACE-Step 1.5, YuE ve DiffRhythm 2 gibi şarkı modelleri önce kaba bir plan üretiyor, sonra sesi bu plana göre oluşturuyor. Plan, anlamsal token ya da LM çıktısı olabilir.
   - Uzun yapı ve melodi bu planla sağlanıyor.

### Küçük ölçekte öğrenmeyi hızlandıran yöntemler

- **REPA (temsil hizalama):**
  - DiT'in ara katmanını, önceden eğitilmiş bir müzik kodlayıcısının (MERT, MuQ) temsillerine hizalayan ek bir kayıp.
  - ACE-Step bunu MERT ve mHuBERT ile kullanıyor (MSVAE makalesine göre, arXiv 2610.17187).
  - Görüntüde yakınsamayı belirgin hızlandırdığı biliniyor. Müzikte etkisi büyük sistemlerde raporlanmış, küçük veride kontrollü kanıtı az.
  - Yalnızca eğitimde kullanılır; üretimde kodlayıcıya gerek yok.
- **MIDI-REPA (arXiv 2610.20967):**
  - Hizalama hedefi olarak otomatik transkripsiyondan çıkarılan piyano rulosu kullanılıyor.
  - Erken bir DiT katmanında uygulandığında ses kalitesini ve metne uyumu artırdığı raporlanıyor.
  - **Bizim sorunumuza en doğrudan dokunan yöntem bu:** modele "nota yapısını" bir ek kayıpla öğretiyor ve üretimde bir nota planına ihtiyaç bırakmıyor.
  - Önceki nota/kroma rehberi denemelerimizden farkı: orada rehber bir girdiydi. Burada rehber yalnızca eğitimde iç temsili yönlendiren bir hedef.
- **Daha verimli omurga (SSM):** Lee vd. 2026, Transformer yerine durum uzayı modeliyle MusicGen-small'a yakın sonucu %9 FLOP ve %2 veriyle raporluyor (~457 saat, tek GPU).
- **Veri işleme:** ATTM katılımcıları, açıklama–ses uyumu düşük kesitleri ayıklamanın ve iyi açıklamaların ölçek kadar önemli olabileceğini raporluyor (arXiv 2606.07387).
- **Eğitim kararlılığı:**
  - Hibritte 35.800. adımda görülen çöküş, bf16 dikkat katmanlarında bilinen bir sorun.
  - En tutarlı raporlanan çözüm QK-normalization (Inf-DiT, arXiv 2405.04312; Qiu ve Yao, ICLR 2026, arXiv 2510.04212).
  - Bunlara EMA ağırlıkları ve daha düşük öğrenme oranı eklenmeli.

## 4. Projeye öneri — literatürden yapılan çıkarım

Hedef "sıfırdan" kalacaksa en makul yol hibrit hattı büyütmek. Gerekçe:
- Hibrit hat VAE sorununu zaten çözdü (KAD 28,6).
- Yalnızca üretici kısım öğrenmedi, ve literatürdeki en etkili yöntemler tam bu kısmı hedefliyor.

Bu yolda iki aday var.

### Aday A — eldeki 202 saatle: büyük + kararlı + REPA DiT

- **Model:** ~120–150M DiT, FluxAudio-S boyutunda.
- **Kararlılık:** QK-norm, EMA, lr ~1e-4.
- **Eğitim:**
  - Çöküşe karşı korumalı en az ~24 saat.
  - Adım süresi 41M'de 0,21 sn idi. 150M için tahminim ~0,6–0,8 sn; bu ölçülmeli.
- **Ek kayıplar:**
  - MERT REPA, ve/veya basic-pitch ile train transkripsiyonu üzerinden MIDI-REPA.
  - `data/cache/basic_pitch_notes_v1` yalnızca 90 kesit için var. Train'in tamamı için transkripsiyon yeniden çıkarılmalı.

### Aday B — veriyi büyütmek: MTG-Jamendo (~3.777 saat)

- **Veri:** CC lisanslı; ATTM yarışmasının standart verisi.
- **Disk:**
  - Gizil boyutu ~11 MB/saat; 3.777 saat ≈ 42 GB gizil eder.
  - **C:'de şu an 6 GB boş.**
  - Ses indir → gizile çevir → sil biçiminde parça parça işlenmeli; yine de ek disk alanı gerekiyor.
- **Avantaj:** Literatürle doğrudan karşılaştırılabilir hale gelir; yayınlanan taban sistemler (FluxAudio-S, MusicGen-small) aynı veride.
- **Kısıt:** Mühürlü val/test bölmesine dokunmadan yalnızca train'e eklenmeli.

### Kapsam notu

MERT ve MuQ önceden eğitilmiş modeller. Çözücü olarak hazır ACE VAE de öyle. Bu bileşenler "sıfırdan" iddiasının kapsamını daraltır ve makalede açıkça yazılmalı. Önceki kararla aynı ilke: `two-track-plan` notu ve hazır model pilotu.

### Önerilmeyenler

- Aynı 41M modeli daha uzun eğitmek ya da örnekleme ayarlarını yeniden taramak. Kanıt, ölçek ve sinyal eksikliğini gösteriyor.
- AR ile flow matching arasında geçiş yapmak. Kontrollü karşılaştırmada fark küçük.

## Kaynaklar

- Tal, Kreuk, Adi — Auto-Regressive vs Flow-Matching (TMLR 2025): https://arxiv.org/abs/2506.08570
- Lee vd. — Training-Efficient Text-to-Music Generation with State-Space Modeling (2026): https://arxiv.org/abs/2601.14786
- Hsieh vd. — Academic Text-to-Music Grand Challenge (ICME 2026): https://arxiv.org/abs/2605.21538
- UT-AISTimprt ATTM sunumu: https://arxiv.org/pdf/2607.01669
- Score-Aware Training for Text-to-Music: https://arxiv.org/pdf/2606.07387
- MIDI-REPA: https://arxiv.org/abs/2610.20967
- MSVAE (ACE-Step'in REPA kullanımı hakkında): https://arxiv.org/abs/2610.17187
- ACE-Step 1.5 teknik raporu: https://arxiv.org/abs/2602.00744
- Stable Audio Open: https://arxiv.org/abs/2407.14358
- DiffRhythm 2: https://arxiv.org/pdf/2510.22950
- A Tutorial on Generative Models for Music Audio: https://arxiv.org/html/2610.38252v1
- Inf-DiT (QK LayerNorm ile kayıp sıçramalarını önleme): https://arxiv.org/pdf/2405.04312
- Why Low-Precision Transformer Training Fails (ICLR 2026): https://arxiv.org/pdf/2510.04212
