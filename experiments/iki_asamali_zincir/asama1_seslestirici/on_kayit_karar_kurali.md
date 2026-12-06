# Ön kayıt: Aşama 1 — sesleştirici (nota → ses) ön testi

- **Tarih:** 3 Aralık 2026. Eğitimden önce yazıldı.
- **Kaynak plan:** `experiments/iki_asamali_zincir/PLAN.md` §4. Bu dosya o planın uygulanış biçimidir.
- **SHA-256:** Eğitim logunun ilk eğitim satırına (`egit: preregistration sha256=…`) yazılır.
- **Değişiklik kuralı:** Eğitim başladıktan sonra bu dosya değiştirilmez. Gerekirse sonuna tarihli bir "Değişiklik" notu eklenir.

## §1 Soru

Gerçek bir parçanın notaları verildiğinde, rastgele başlangıçtan eğitilmiş sesleştirici kulakta melodik müzik üretiyor mu? Bu müzik, yalnızca stil alan hibrit v2'den belirgin biçimde daha melodik mi?

**Ölçmediği şey:** Bu test bütün iki aşamalı zinciri ölçmez. Notalar gerçek parçadan geldiği için beste yükü modelin üzerinde değildir.

## §2 Kurulum (`config.yaml`)

**Veri:**
- train 3.001 parça / 202,6 sa, validation 299. Mühürlü test okunmaz.
- **Gizil:** `data/cache/ace_vae_latents`. ACE-Step 1.5 VAE, 25 kare/sn, 64 kanal, donmuş. v1 ve v2 ile aynı.
- **Nota rulosu:** `data/cache/basic_pitch_roll_25fps_v2`, `kod/nota_rulosu.py` ile çıkarıldı.
  - Paketle gelen Basic Pitch ICASSP 2022 ONNX modeli, CPU. SHA-256 `2c3c1d14…`; GitHub'daki resmi dosyayla birebir aynı.
  - 88 tuş (MIDI 21–108): Basic Pitch'in kendi çıktısı. Rulo daraltılmaz, ana melodi ayrılmaz.
  - **Neden yeni rulo?** v2'nin rulosu (`basic_pitch_roll_25fps`), Basic Pitch karelerini saniyede 86 kare sayarak ortalıyordu. `run_inference`'ın gerçek çıktısı ortalama 86,58 kare/sn (pencere başına 142 kare / 36.164 örnek). Bu yüzden o rulo sesin gerisinde kayıyordu: zamanın yaklaşık %0,7'si kadar, 50. saniyede yaklaşık 0,35 sn. Ayrıca her parçanın son ~%0,7'sini kapsamıyordu.
  - Yeni rulo her ham kareyi gerçek başlangıç zamanına göre ortalıyor.
  - **Kontrol:** 3 parçada, %15 / %50 / %85 konumlarında, 20 sn'lik gerçek kesitin kendi notalarına karşı en iyi gecikme 0 kare çıktı (r = 0,987–0,995).
- **Örnekleme:**
  - Pencere 30 sn (750 kare).
  - Stil/sanatçı dengeli örnekleme (güç 0,5 / 0,5), v2 ile aynı.
  - Validation penceresi parçanın ortasındaki 30 sn'dir.

**Model (`kod/model.py`):**
- v2 DiT gövdesi: 768 genişlik, 16 blok, 12 kafa, FF ×4, dropout 0,1, QK-norm, adaLN-single, rectified flow.
- **120,1M parametre.** v2'nin REPA başlığı yok; yerine nota girişi var.
- **Nota girişi:** Her karede `Linear(88 → 768)`, gizil girdisine eklenir.
- **Nota boşken:** Öğrenilen bir "boş nota" vektörü kullanılır.
- **Başlangıç:** Rastgele. v2 ağırlıkları kullanılmaz.

**Eğitim (`kod/egit.py`):**
- **v2 ile aynı ayarlar:**
  - AdamW (0,9 / 0,95), wd 0,01, lr 1e-4.
  - 5.000 adım ısınma, sonra kosinüsle 1e-5'e.
  - bf16, grad clip 1,0, EMA 0,9995, batch 16, tohum 0.
- **Adım sayısı:** `max_steps = min(300.000, floor(24 sa / adım süresi))`. Adım süresi `hiz_testi.json`'dan gelir.
- **Kayıp:** Yalnızca flow MSE.
- **Koşul boşaltma** (örnek başına):
  - %10 olasılıkla stil ve nota birlikte boş.
  - Kalan örneklerde stil %10, nota %10 olasılıkla, birbirinden bağımsız boş.
- **Validation:**
  - Her 4.000 adımda, EMA ağırlıklarıyla.
  - Her validation parçasının ortadaki 30 sn'si, notası ve stiliyle; 4 sabit gürültü/t çekilişi (tohum 1234), CFG yok.
  - `best.pt` en düşük validation flow kaybıdır. Sabır 10.

**Üretim (`kod/uret.py`):**
- EMA `best.pt`, Euler 50 adım.
- CFG 3: (stil + nota) ile (boş stil + boş nota) arasında.
- 30 sn üretilir, 5–25 sn tutulur, mono, 48 kHz.
- Nota: ilgili validation parçasının ortadaki 30 sn'lik penceresinin rulosu.
- Bu ayarlar dinlemeden önce sabittir. Ayar taraması yapılmaz.

## §3 Eğitim sırasında kurallar

**Çökme koruması (v2 ile aynı):**
- 10.000. adımdan sonra, 100 adımlık ortalama eğitim kaybı görülen en düşük değerin 1,3 katını 3 kayıt üst üste aşarsa koruma devreye girer.
- Model `last.pt`'ye döner ve lr yarıya iner. En fazla 3 kez.
- Dördüncüde eğitim durur ve o ana kadarki `best.pt` kullanılır.

**Kısa deneme kapısı:**
- Saf eğitimin 2. saatinden sonraki ilk validation'da `best.pt` ile 10 kesit üretilir.
- Her stil için: o stilin ilk ölçüm parçasının (`<stil>_0`) notaları kullanılır, tohum = stil sırası.
- Kesitlerin en fazla 5'i sessiz ya da NaN olabilir.
- Ortalama PQ, aynı tohumla saf gürültü gizilinin PQ'sundan en az 0,5 yüksek olmalı (alt sınır 5,0).
- Kapıdan geçilemezse eğitim durur. Karar: "kısa denemede başarısız" → iki aşamalı yol kapanır.

## §4 Dinleme ve ölçüm parçaları (`kod/ortak.py`)

**Dinleme grupları** (`listening_groups`):
- Stil başına 2 validation parçası, `random.Random(61)` ile seçilir.
- Önce hiçbir istemde ya da dinlemede kullanılmamış parçalardan seçilir.
- Yetmezse, hazır model pilotunda yalnızca istem olarak kullanılmış ve v1/v2 dinlemesine girmemiş parçalardan tamamlanır.
- v1 ve v2 dinleme parçaları hiç seçilmez.
- Grup n'nin tohumu 100 + n.

**Ölçüm parçaları** (`measure_tracks`):
- Dinleme gruplarına girmeyen validation parçalarından, stil başına 10 tane, `random.Random(71)` ile seçilir.
- newage'de yalnızca 9 parça kalıyor; hepsi alınır. Toplam **99 kesit**. Bu, PLAN.md'deki "stil başına 10"dan zorunlu bir sapmadır.

## §5 Kör dinleme ve karar

**Kesitler:** 20 grup × 4 kesit. Harfler (W X Y Z) ve grup sırası `random.Random(67)` ile karıştırılır. -20 LUFS, 44,1 kHz mono.

| Kesit | Ne |
|---|---|
| gercek | Parçanın orijinal sesinden, sesleştiricinin ürettiği 20 sn'nin aynısı (ortadaki 30 sn penceresinin 5–25. sn'si) |
| seslestirici | Aynı pencerenin notaları ve parçanın stiliyle |
| hibrit_v2 | `hibrit_v2_repa/checkpoints/best.pt` (EMA), yalnızca stil, v2'nin kendi üretim ayarlarıyla |
| sifirdan | `transformer_style10_ton_kaydirma` best.pt (kopyası `models/sifirdan_en_iyi_2026-11-19`), yalnızca stil, kendi değerlendirme ayarıyla |

**Sorular:** Melodi, kalite, stil (1–5), önceki dinlemelerle aynı.

**Tek ana hipotez (çoklu test düzeltmesi yok):**
- **H1:** seslestirici − hibrit_v2, melodi. Grup başına fark, iki yönlü Wilcoxon, α = 0,05.
- En az 16 tam grup gerekir.

**Karar** (`kod/analiz.py`):

| Sonuç | Karar |
|---|---|
| H1 anlamlı (p < 0,05) ve ortalama fark ≥ +0,5 | **Geçti:** Aşama 2'nin (besteci) ön kaydı kullanıcıyla hazırlanır |
| H1 anlamlı pozitif ama fark < +0,5 | **Küçük:** raporlanır; Aşama 2'ye geçişe kullanıcı karar verir |
| H1 anlamlı değil | **Geçmedi:** iki aşamalı yol kapanır → ince ayar |
| H1 anlamlı negatif | **Daha kötü:** yol kapanır → ince ayar |

**Raporlanan, karara girmeyen:**
- seslestirici − hibrit_v2: kalite, stil.
- seslestirici − sifirdan: üç soru.
- Her kaynak − gercek.
- Üç soruya aynı puan verilen kesit sayısı.

## §6 Otomatik ölçüler (karara girmez; dinleme bitene kadar kullanıcıya gösterilmez)

**Kaynaklar:**
- **referans:** Dinleme ve ölçüm parçaları dışındaki validation parçalarının ortadaki 20 sn'si. FAD/KAD tabanı: iki yarı birbirine karşı.
- **gercek:** 99 ölçüm parçasının, sesleştiricinin ürettiği 20 sn'lik orijinali.
- **vae_tavan:** Aynı parçaların önbellekteki ACE gizillerinin çözülmüş hali. VAE'nin üst sınırı.
- **seslestirici:** 99 kesit, tohum 3000 + k.
- **hibrit_v2, sifirdan:** v2 deneyinin mevcut 100'er ölçüm kesiti; yeniden üretilmez.

**Ölçüler:**
- `kod/olc.py`, v2 ile aynı tanımlar: FAD-CLAP, KAD, CLAP stil ve doğruluk, KL-PaSST, Audiobox PQ/PC/CE/CU, E1 (yalnızca raporlanır; dinlemeyi durdurmaz, PLAN §4.7).
  - **Tek fark, KL-PaSST:** Stil ortalaması v2'de yalnızca referanstan alınıyordu. Burada referans + gercek'in, yani bütün gerçek kesitlerin ortalaması alınır. Sebep: newage'in bütün validation parçaları dinleme ve ölçüm setine gidiyor, referansta hiç newage parçası kalmıyor. Gerçek kesitler, kendi stillerinin geri kalan gerçek kesitlerine karşı ölçülür (birini dışarıda bırakarak).
  - **Referans boyutu:** 180 kesit. newage referansta yok; bu yüzden FAD/KAD referansında da newage yoktur.
- `kod/melodi_olc.py`:
  - Melodi istatistikleri.
  - **Nota takibi** (gercek, vae_tavan, seslestirici): Üretilen sese Basic Pitch yeniden uygulanır, zamanı doğru ortalamayla 25 kare/sn'ye indirilir ve aynı 20 sn'nin girdi rulosuyla karşılaştırılır.
    - kare düzeyinde nota F1,
    - 12 perde sınıfına katlanmış kroma korelasyonu.
  - **Eşik:** 0,3, Basic Pitch'in kendi kare eşiği. PLAN.md §4.7 0,5 diyordu. Kod testinde ortalanmış olasılıkların nadiren 0,5'i geçtiği görüldü; gerçek ses kendi notalarına bile F1 0,08 verdi. Bu yüzden 0,3'e geçildi. Ölçü karara girmez.

## §7 Sınırlar

- Bu test yalnızca seslendirmeyi ölçer.
- gercek ile seslestirici kesitleri aynı melodiyi taşır. Harfler karışık olsa da dinleyici bunu fark edebilir; körlük kısmen bozulur.
- Tek dinleyici, 20 grup. Yalnızca büyük farklar gösterilebilir.
- Validation parçaları model seçiminde kullanılır; sonuç bağımsız test değildir.
- Notalar Basic Pitch çıktısıdır: çok sesli, eşlik dahil, her notası doğrulanmamış.

## §8 Kapsam ifadesi

- Üretici (sesleştirici), aynı 202,6 saatlik veriyle rastgele başlangıçtan eğitildi.
- **Hazır ve donmuş bileşenler:**
  - ACE-Step VAE: ses kodlayıcı/çözücü.
  - Basic Pitch: nota çıkarıcı.
  - CLAP, PaSST, Audiobox: yalnızca ölçüm.
- Sistem "tamamen sıfırdan" diye sunulmaz.
