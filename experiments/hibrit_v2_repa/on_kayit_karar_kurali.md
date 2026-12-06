# Ön kayıt: hibrit v2 — büyük, kararlı, MIDI-REPA'lı DiT

Tarih: 1 Aralık 2026. Bu dosya eğitimden önce yazıldı. SHA-256 değeri eğitim logunun ilk satırına yazılır.
Eğitim başladıktan sonra yapılan her değişiklik, aşağıda tarihli bir "Değişiklik" notuyla eklenir.

## §1 Soru ve gerekçe

Hibrit v1'in sonucu:
- Donmuş ACE-Step VAE ile 41M'lik DiT'imiz, kör dinlemede sıfırdan modelden iyi çıkmadı. Melodi 1,60'a 1,90.
- KAD ise 162,9'dan 28,6'ya indi.

Bu yüzden darboğaz ses temsili değil, üretici modelin müzikal yapıyı öğrenememesi
(`docs/ses_sentezi_literatur_2026-12-01.md`).

**Soru:** Literatürün en küçük işe yarayan bölgesine yaklaşan bir üretici, aynı 202,6 saatlik veriyle kulakta
sıfırdan modelden daha melodik müzik üretir mi? Bu üretici:
- ~120M parametreli,
- kararlı eğitilen (QK-norm, EMA, düşük lr),
- nota yapısına ek bir eğitim sinyali alan (MIDI-REPA) bir DiT.

**Sınır:** Üç değişiklik aynı anda yapılıyor: boyut, kararlılık, REPA. Olumlu bir sonuç hangisinden geldiğini
söylemez. Sonuç olumluysa ayrıştırma ayrı bir ön kayıtla yapılır.

## §2 Kurulum (config.yaml)

**Veri:**
- train 3.001 parça / 202,6 sa, validation 299. Mühürlü test okunmaz.
- v1'in gizilleri, aynen: ACE-Step 1.5 VAE, 25 kare/sn, 64 kanal.
- Pencere 30 sn. Stil/sanatçı dengeli örnekleme, %15 boş stil.

**Nota hedefleri:**
- Spotify Basic Pitch, paket içindeki ONNX modeli, CPU.
- Bu, kullanıcının `basic_pitch_secilen36` deneyinde kulakla kontrol ettiği etiketleyici.
- Çıktısı 88 tuşluk nota olasılığı. Her gizil karesine ortalanır ve uint8 olarak saklanır
  (`data/cache/basic_pitch_roll_25fps`, `kod/nota_hedefi.py`).
- Hizalama kontrolü: bir parçada etkinlik korelasyonu 0,987.

**Model:**
- 768 genişlik, 16 blok, 12 kafa, 120,7M parametre.
- adaLN-single ve rectified flow, v1 ile aynı.
- **QK-norm:** dikkat öncesi, kafa başına RMSNorm.
- **MIDI-REPA:** 4. bloktan sonra 2 katmanlı MLP, 88 tuşu tahmin eder. Yumuşak hedefle BCE, ağırlık 0,5, her t'de. Bu başlık üretimde kullanılmaz.

**Eğitim:**
- AdamW (0,9 / 0,95), wd 0,01, lr 1e-4.
- 5.000 adım ısınma, sonra kosinüsle 1e-5'e iniş.
- bf16, grad clip 1,0, EMA 0,9995.
- Bütçe 24 saat saf eğitim. `max_steps = min(300.000, floor(24 sa / adım süresi))`; adım süresi `hiz_testi.json`'dan gelir.
- Her 4.000 adımda EMA ağırlıklarıyla validation flow kaybı ölçülür. `best.pt` en düşük olandır; sabır 10.
- Validation REPA kaybı yalnızca kaydedilir.

**Üretim:**
- EMA `best.pt`, Euler 50 adım, CFG 3.
- 30 sn üretilir, 5–25 sn arası tutulur, mono.
- Bu ayarlar v1 ile aynı ve dinlemeden önce sabit. Ayar taraması yok.

## §3 Eğitim sırasında kurallar

**Çökme koruması:**
- 100 adımlık ortalama eğitim flow kaybı, 10.000. adımdan sonra görülen en düşük değerin 1,3 katını 3 kayıt üst üste aşarsa koruma devreye girer.
- Model son validation durumuna (`last.pt`) döner ve lr yarıya iner.
- En fazla 3 geri dönüş yapılır. Dördüncüde eğitim durur ve o ana kadarki `best.pt` kullanılır.
- Geri dönüşler raporlanır.

**Kısa deneme kapısı:**
- Saf eğitimin 2. saatinden sonraki ilk validation'da `best.pt` ile 10 kesit üretilir (stil başına bir, seed = stil sırası).
- Kesitlerin en fazla 5'i sessiz ya da NaN olabilir.
- Ortalama PQ, aynı seed'le saf gürültü gizilinin PQ'sundan en az 0,5 yüksek olmalı (alt sınır 5,0).
- Kapıdan geçilemezse eğitim durur. Karar: "kısa denemede başarısız".

## §4 Ölçüm seti ve güvenlik kontrolü

**Ölçüm seti** (`kod/uret.py --asama olcum`, `kod/olc.py`, `kod/melodi_olc.py`):
- 10 stil × 10 seed (3000–3009) = 100 kesit. Her kesit 20 sn.
- Beş kaynak:

| Kaynak | Ne |
|---|---|
| hibrit_v2 | bu deneyin modeli |
| hibrit_v1 | `hibrit_gizil_pilotu/checkpoints/best.pt` |
| sifirdan | `transformer_style10_ton_kaydirma/checkpoints/best.pt` |
| ace_sifir | ince ayarsız ACE-Step, açıklama "<stil>, instrumental" |
| gercek | referans |

- **Referans:** dinleme grubuna girmeyen bütün validation parçalarının ortadaki 20 saniyesi.
- **Gerçek–gerçek tabanı:** referans iki yarıya bölünür ve yarılar birbirine karşı ölçülür. Bu, ölçünün ulaşılabilir alt sınırını gösterir.

**Ölçüler** (hepsi raporlanır, hiçbiri karara girmez):

1. **FAD-CLAP:** Resmi LAION-CLAP müzik checkpoint'i (`laion_clap`, HTSAT-base, `music_audioset_epoch_15_esc_90.14.pt`; ATTM 2026'nın FAD modeli), 10 sn pencereler. Kesit sayısı az olduğu için yanlı olabilir; bu not edilir.
2. **KAD-CLAP:** HF `laion/larger_clap_music` ses gömmeleri, medyan bant genişliği. Az örnekte yansız. v1 ile aynı tanım.
3. **CLAP stil uyumu:** Resmi LAION-CLAP ile kesit ve "<stil metni> music" arasındaki kosinüs. Ayrıca 10 stil arasında sıfır-atış doğruluğu.
   - Not: HF modelinin metin kolu transformers 4.57 ile bütün metinlere neredeyse aynı vektörü veriyor (kosinüs 0,999; 1 Aralık 2026'da kontrol edildi). Bu yüzden metin işleri için kullanılmıyor.
4. **KL-PaSST:** AudioSet sınıf dağılımı (softmax), KL(stil referans ortalaması ‖ kesit). MusicGen/AudioLDM ölçüsünün, eşleşmiş metin olmadan kullanılan biçimi.
5. **Audiobox Aesthetics:** PQ, PC, CE, CU.
6. **Melodi ölçüleri:** Basic Pitch ile çıkarılır. Her biri için kaynak ortalaması ve gerçek referansa mutlak uzaklık raporlanır.
   - Nota bulunan kare oranı,
   - saniyedeki nota başlangıcı,
   - perde sınıfı entropisi,
   - ton netliği (Krumhansl–Kessler profiline en yüksek korelasyon).
7. **E1 ezberleme:** v1 ile aynı tanım. Kesitin en yakın train penceresine CLAP kosinüsü, validation'ın 99. yüzdeliğini aşıyor mu?

**Güvenlik kararı:** hibrit_v2'nin 100 kesitinden 20'den fazlası E1 eşiğini aşarsa karar "ezberleme" olur ve dinleme yapılmaz.

## §5 Kör dinleme ve karar

**Gruplar:**
- 20 grup: stil başına 2 validation parçası, `random.Random(53)` ile seçilir. Grup n'nin seed'i 100 + n.
- Önce hiçbir istemde ya da dinlemede kullanılmamış parçalardan seçilir.
- Bir stilde böyle 2 parça yoksa (newage'de 1 tane var), eksik, hazır model pilotunun istem parçalarından tamamlanır.
- v1 dinlemesinin parçaları hiçbir zaman seçilmez.

**Kesitler:**
- Her grupta 4 kesit: gercek (parçanın ortadaki 20 sn'si), sifirdan, hibrit_v1, hibrit_v2.
- Harfler her grupta yeniden karıştırılır.
- -20 LUFS, 44,1 kHz mono. Sorular önceki dinlemelerle aynı: melodi, kalite, stil (1–5).

**Hipotezler:**
- **H1:** hibrit_v2 − sifirdan, melodi.
- **H2:** hibrit_v2 − sifirdan, kalite.
- Grup başına fark, iki yönlü Wilcoxon, iki test üzerinde Holm, α = 0,05. En az 16 tam grup gerekir.

**Karar:**

| Sonuç | Karar |
|---|---|
| H1 anlamlı pozitif ve ortalama fark ≥ +0,5 | **Melodi iyileşti:** hibrit v2 arayüze eklenir; sonraki adım ayrıştırma (boyut / REPA) ve daha çok veri |
| H1 değil, H2 anlamlı pozitif | **Kısmi:** ses kalitesi iyileşti, melodi iyileşmedi; melodi için ayrı sinyal (planlayıcı) gerekir |
| H1 anlamlı pozitif ama fark < +0,5 | **Küçük iyileşme:** raporlanır, arayüze eklenmez |
| İkisi de anlamlı değil | **Fark gösterilemedi:** ölçek + REPA bu veriyle yetmedi; sonraki aday veri büyütme |
| Herhangi biri anlamlı negatif | **Daha kötü:** bu kurulum bırakılır |

**Raporlanan, karara girmeyen:**
- hibrit_v2 − sifirdan, stil.
- hibrit_v2 − hibrit_v1, üç soru.
- Her kaynak − gercek.
- §4'teki bütün ölçüler.

**Sınırlar:**
- Tek dinleyici. Dinleyici aynı zamanda proje sahibi.
- 20 grup yalnızca büyük farkları gösterebilir.
- Validation parçaları model seçiminde (`best.pt`) kullanılıyor; bağımsız test değildir.

## §6 Kapsam notu

Önceden eğitilmiş bileşenler ve rolleri:
- **ACE-Step VAE:** ses kodlayıcı/çözücü, donmuş.
- **Basic Pitch:** yalnızca eğitim hedefi.
- **CLAP, PaSST, Audiobox:** yalnızca ölçüm.

Üretici DiT sıfırdan eğitilir. Makalede sistem "tamamen sıfırdan" olarak sunulmaz.
