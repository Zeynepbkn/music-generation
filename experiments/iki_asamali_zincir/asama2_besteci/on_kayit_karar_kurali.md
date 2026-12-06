# Ön kayıt: Aşama 2 — besteci (stil → nota) ve bütün zincirin testi

- **Tarih:** 4 Aralık 2026. Eğitimden önce yazıldı.
- **Sürüm 2 (5 Aralık 2026):** Yalnızca §3'teki eğitim içi kontrol değişti; geri kalan her şey sürüm 1 ile aynı. Gerekçe: §9.
- **Kaynak plan:** `experiments/iki_asamali_zincir/PLAN.md` §5 ve değişiklik günlüğündeki 4 Aralık kararları. Bu dosya o planın uygulanış biçimidir.
- **SHA-256:** Eğitim logunun ilk eğitim satırına (`egit: preregistration sha256=…`) yazılır.
- **Değişiklik kuralı:** Eğitim başladıktan sonra bu dosya değiştirilmez. Gerekirse sonuna tarihli bir "Değişiklik" notu eklenir.

## §1 Soru

Kullanıcı yalnızca stil seçtiğinde zincir (besteci → sesleştirici → ACE VAE) kulakta, yalnızca stil alan hibrit v2'den belirgin biçimde daha melodik müzik üretiyor mu?

- **Aşama 1'den farkı:** Aşama 1'de notalar gerçek parçadan geliyordu (üst sınır: melodi 3,95). Burada notaları besteci üretir; beste yükü modeldedir.
- **Ölçmediği şey:** Bestecinin tek başına "iyi beste" yapıp yapmadığı. Bu, piyano kontrolü (§5) ve rulo ölçüleriyle (§6) yalnızca raporlanır.

## §2 Kurulum (`config.yaml`)

**Veri:**
- Yalnızca train bölümünün nota ruloları: 3.001 parça / 202,6 sa. Besteci ses görmez. validation 299 parça yalnızca kayıp ve model seçimi için kullanılır; mühürlü test okunmaz.
- **Rulo:** `data/cache/basic_pitch_roll_25fps_v2` (Aşama 1 ile aynı, zamanı doğru). 88 tuş (MIDI 21–108), 25 kare/sn, yumuşak olasılık (uint8 = round(255·p)).
- **Normalleştirme:** Her tuş kendi train ortalaması ve standart sapmasıyla. `rulo_istatistik.json`: 18.235.169 kare; ortalama 0,1221; std 0,0021–0,1322. Hiçbir tuşta std alt sınıra (1e-3) takılmadı.
- **Augmentation yok:** Transpozisyon ve zaman esnetme yok. Gerekçe: ön kontrol (`on_kontrol/olcumler/sonuc.md`, ön kayıt SHA `a1ebeeb4…`). Sesleştirici kaydırılmış rulolarda kalite kaybetti; keskin rulolar ise nota takibini çökertti.
- **Örnekleme:** 30 sn pencere (750 kare), stil/sanatçı dengeli (0,5 / 0,5). Validation penceresi parçanın ortadaki 30 sn'si.

**Model (`kod/besteci_model.py`):**
- Aşama 1 / hibrit v2 gövdesi: 768 genişlik, 16 blok, 12 kafa, FF ×4, dropout 0,1, QK-norm, adaLN-single, rectified flow. **120,1M parametre**, rastgele başlangıç.
- Veri gizil yerine 88 kanallı normalleştirilmiş rulodur. Tek koşul stildir (boş stil = 11. indeks).

**Eğitim (`kod/egit.py`):**
- Aşama 1 ile aynı ayarlar:
  - AdamW (0,9 / 0,95), wd 0,01, lr 1e-4.
  - 5.000 adım ısınma, sonra kosinüsle 1e-5'e.
  - bf16, grad clip 1,0, EMA 0,9995, batch 16, tohum 0.
- **Adım sayısı:** `max_steps = min(300.000, floor(24 sa / adım süresi))`. Kod testindeki hız: 0,634 sn/adım, yani ~136.000 adım. Gerçek değer `hiz_testi.json`'dan gelir.
- **Kayıp:** Flow MSE.
- **Stil boşaltma:** %15, hibrit v2'nin `null_condition_prob` değeri.
- **Validation:** Her 4.000 adımda, EMA ile, ortadaki 30 sn; 4 sabit gürültü/t çekilişi (tohum 1234), CFG yok. `best.pt` en düşük validation flow kaybıdır. Sabır 10.

**Üretim (`kod/uret.py`, `kod/zincir.py`):**
- **Besteci:** EMA `best.pt`, Euler 50 adım, stil CFG 3 (hibrit v2 ile aynı). Çıktı ters normalleştirilir ve [0, 1]'e kırpılır.
- **Sesleştirici:** Aşama 1'in `best.pt`'si (EMA, 142.248. adım), donmuş, Aşama 1'in kendi ayarlarıyla (50 adım, CFG 3).
- **Tohumlar:** Besteci ile sesleştirici aynı tohumu kullanır. 30 sn üretilir, 5–25 sn tutulur, mono, 48 kHz.
- Bu ayarlar dinlemeden önce sabittir; ayar taraması yapılmaz.

## §3 Eğitim sırasında kurallar

**Çökme koruması:** Aşama 1 ile aynı. 10.000. adımdan sonra 100 adımlık ortalama kayıp, en düşük değerin 1,3 katını 3 kez üst üste aşarsa `last.pt`'ye dönülür ve lr yarıya iner. En fazla 3 kez; dördüncüde durulur.

**Öğrenme kontrolü (sürüm 2).** Amacı kaliteyi ölçmek değil, öğrenmeyen bir modelle eğitime devam etmemektir. Kalite yalnızca eğitimin sonunda dinlemeyle ölçülür (§5–§8).

- **Referans (eğitimden önce, 0. adım):** Öğrenmemiş besteci aynı 10 tohumla 10 rulo üretir ve bunların sürekliliği ölçülür.
- **Kontrol (saf eğitimin her 12 saatinde):** 12. saatten sonraki ilk validation'da ve 24. saatte (eğitimin sonunda) yapılır. Eğitim daha erken biterse bekleyen kontrol sonda yapılır.
  - `best.pt` ile 10 rulo üretilir (her stil için bir tane, tohum = stil sırası).
  - Süreklilik ölçülür (`rulo_olc.sureklilik`: ardışık kareler arasındaki korelasyon, kesilen 20 sn).
- **Geçme şartı:** 10 rulonun süreklilik ortancası, öğrenmemiş modelin en yüksek değerinden büyük olmalı.
- **Kalırsa:** Eğitim durur. Karar "öğrenme yok" → sonuç raporlanır → ince ayar yolu (PLAN §3). Dinleme yapılmaz.
- **İzleme (karara girmez):** Her validation'da (4.000 adımda bir) EMA modeliyle aynı 10 tohumdan rulo üretilir. Süreklilik ortancası, en düşük ve en yüksek değeri ve gerçek düzeydeki rulo sayısı `egriler/sureklilik.csv`'ye yazılır. Amaç notaların oturup oturmadığını eğitim boyunca görmek ve makale için ikinci bir öğrenme eğrisi elde etmek.
- **Yalnızca raporlananlar (karara girmez):**
  - Rulolar sesleştiriciden geçirilir: sessiz/NaN sayısı, Audiobox PQ ve aynı tohumla çözülmüş saf gürültünün PQ'su.
  - Gerçek düzeyde sürekli rulo sayısı (süreklilik ≥ validation rulolarının 1. yüzdeliği).
- **Neden süreklilik?** Ortalama ve yoğunluk ölçüleri ayırt etmedi, çünkü her tuş ayrı normalleştirildiği için gürültü de gerçek ortalamaları tutturuyor. Süreklilik ayırt ediyor:
  - öğrenmemiş besteci: ortanca 0,000, en yüksek 0,010 (5 Aralık kod testi, aynı tohumlar);
  - gerçek rulolar: 0,849–0,98 (299 validation parçası).

## §4 Dinleme ve ölçüm parçaları (`kod/ortak2.py`)

**Dinleme grupları** (`listening_groups2`):
- Stil başına 2 validation parçası, `random.Random(73)` ile.
- Daha önce dinlenmiş parçalar (hibrit v1, hibrit v2, Aşama 1 dinlemeleri) hiç seçilmez.
- Önce hiç istem olarak kullanılmamış parçalardan seçilir; yetmezse hazır model pilotunun istem parçalarından tamamlanır.
- Grup n'nin tohumu **200 + n**. Önceki dinlemeler aynı stil sırasıyla 100 + n kullandı; aynı tohum, hibrit v2 ve sıfırdan kesitlerini birebir tekrar ederdi.
- Kod testinde 20 parçanın 13'ü Aşama 1'in ölçüm parçalarındandı. Bu parçalar hiç dinlenmedi, yalnızca otomatik ölçüldü.

**Ölçüm seti:**
- Aşama 1'in 99 ölçüm adı (`<stil>_<k>`, tohum 3000 + k). Besteci bu stil ve tohumla rulo üretir; zincir aynı tohumla seslendirir.
- Besteci parçaların notasını kullanmaz. Bu yüzden zincir kesitinin "aslı" yoktur; gercek kesitler yalnızca dağılım tabanıdır.

## §5 Kör dinleme ve karar

**Ana sayfa (önce):** 20 grup × 4 kesit. Harfler (W X Y Z) ve grup sırası `random.Random(83)` ile karıştırılır. -20 LUFS, 44,1 kHz mono. Port 8609.

| Kesit | Ne |
|---|---|
| gercek | Grup parçasının ortadaki 30 sn penceresinin 5–25. sn'si |
| zincir | Besteci (grubun stili, tohum 200 + n) → sesleştirici (aynı tohum) |
| hibrit_v2 | `hibrit_v2_repa/checkpoints/best.pt` (EMA), yalnızca stil, kendi ayarlarıyla, tohum 200 + n |
| sifirdan | `transformer_style10_ton_kaydirma` best.pt (kopyası `models/sifirdan_en_iyi_2026-11-19`), yalnızca stil, kendi ayarlarıyla, tohum 200 + n |

**Sorular:** Melodi, kalite, stil (1–5), önceki dinlemelerle aynı.

**Tek ana hipotez (çoklu test düzeltmesi yok):**
- **H1:** zincir − hibrit_v2, melodi. Grup başına fark, iki yönlü Wilcoxon, α = 0,05.
- En az 16 tam grup gerekir.

**Karar** (`kod/analiz.py`, PLAN §3):

| Sonuç | Karar |
|---|---|
| H1 anlamlı (p < 0,05) ve ortalama fark ≥ +0,5 | **Geçti:** Zincir arayüze eklenir ve makaleye girer |
| H1 anlamlı pozitif ama fark < +0,5 | **Küçük:** Raporlanır; sonraki adıma kullanıcı karar verir |
| H1 anlamlı değil | **Geçmedi:** Sonuç raporlanır → ince ayar yolu |
| H1 anlamlı negatif | **Daha kötü:** Sonuç raporlanır → ince ayar yolu |

**Raporlanan, karara girmeyen:**
- zincir − hibrit_v2: kalite, stil.
- zincir − sifirdan: üç soru.
- Her kaynak − gercek.
- Üç soruya aynı puan verilen kesit sayısı.

**Piyano kontrolü** (PLAN §5; ana sayfadan **sonra** dinlenir; port 8610):
- 20 grup × 2 kesit: `besteci_piyano` (zincir kesitinin besteci rulosu) ve `gercek_piyano` (grup parçasının aynı 20 sn'lik kendi rulosu).
- **Seslendirme:** İkisi de aynı sade tonla seslendirilir. Bu ton, projenin önceki nota kontrollerinde kullanılan `src/data/note_extraction.synthesize` (sinüs + 2 harmonik). Notalar, rulo 0,3'ü geçtiği ve en az 4 kare (160 ms) sürdüğü yerlerdir. 4 kare, Basic Pitch'in varsayılan en kısa nota süresinden (127,70 ms) gelir.
- Harfler A B, `random.Random(89)`. Yalnızca melodi sorusu.
- Raporlanır (besteci_piyano − gercek_piyano, Wilcoxon); karara girmez.
- Zincir başarısız olursa sorunun notalarda mı seslendirmede mi olduğunu ayırmak için kullanılır.

## §6 Otomatik ölçüler (karara girmez; dinleme bitene kadar kullanıcıya gösterilmez)

- **`kod/olc.py`:** Aşama 1'in ölçüleri, aynı tanımlar. Kaynaklar:
  - referans (Aşama 1'in 180 kesiti),
  - gercek ve seslestirici (Aşama 1'in 99 kesiti; seslestirici = zincirin üst sınırı),
  - **zincir** (99),
  - hibrit_v2 ve sifirdan (v2 deneyinin 100'er kesiti).
- **`kod/melodi_olc.py`:** Basic Pitch melodi ölçüleri (nota oranı, başlangıç hızı, perde entropisi, ton netliği). Zincir burada hesaplanır; diğer kaynaklar Aşama 1'in `melodi.json`'undan alınır.
- **`kod/rulo_olc.py`:** Besteci rulolarının gerçek rulolarla karşılaştırması, kesilen 20 sn üzerinde.
  - Kaynaklar: referans (180), gercek (99), besteci (99).
  - Ölçüler: süreklilik, ortalama nota süresi, ortalama değer, aktif kare oranı, çok seslilik, başlangıç hızı, ortalama perde, perde entropisi, ton netliği.
  - **E1_rulo (ezber kontrolü):** 5 kare/sn kroma; her train penceresine (20 sn, 5 sn adım) en yüksek Pearson r. Eşik: gerçek validation rulolarının (referans + gercek) 99. yüzdeliği. Eşiği aşan besteci rulosu sayısı raporlanır.

## §7 Sınırlar

- **Tek dinleyici, 20 grup.** Yalnızca büyük farklar gösterilebilir.
- **Validation parçaları** model seçiminde kullanılır; sonuç bağımsız test değildir.
- **Notalar** miks kayıtların Basic Pitch transkripsiyonudur: çok sesli, eşlik ve bateri kaynaklı pes notalar dahil. Besteci bu dağılımı öğrenir. Kaynak ayırma ileride bir seçenek olarak kalır (kullanıcı kararı, 4 Aralık).
- **Piyano kontrolü** gerçek piyano tınısı değildir, sade bir tondur. PLAN §5 "basit bir piyano sesi" diyordu; projede sample tabanlı bir sentezleyici yok, bu yüzden önceki nota kontrollerinin tonu kullanılır.
- **Ayarlar ayarlanmadı:** Besteci CFG'si ve adım sayısı hibrit v2'den alındı.

## §8 Kapsam ifadesi

- Besteci, aynı 202,6 saatlik verinin nota rulolarıyla rastgele başlangıçtan eğitildi. Sesleştirici Aşama 1'de aynı veriyle rastgele başlangıçtan eğitildi.
- **Hazır ve donmuş bileşenler:**
  - ACE-Step VAE: ses kodlayıcı/çözücü.
  - Basic Pitch: nota çıkarıcı.
  - CLAP, PaSST, Audiobox: yalnızca ölçüm.
- Sistem "tamamen sıfırdan" diye sunulmaz.

## §9 Sürüm 2'nin gerekçesi (5 Aralık 2026)

- **İlk deneme:** Sürüm 1'le (SHA `a323294d…da3a`) 4 Aralık 19:09'da başladı.
  - Sürüm 1'in kapısı 2. saatte gerçek müzik düzeyinde süreklilik istiyordu (10 rulonun en az 5'i ≥ 0,873).
  - 16.000. adımda (2,65 sa) ses şartı geçti (PQ 7,62), nota şartı kaldı (0/10; ortanca 0,485). Eğitim durdu.
- **Sapma denemesi:** Kayıtlı bir sapmayla 5 Aralık 00:43'te devam edildi; kullanıcı 01:04'te durdurdu.
- **Kullanıcı kararı:**
  - Kapı, bütçenin %11'inde gerçek düzey istediği için yanlış tasarlanmıştı.
  - İlk denemenin bütün dosyaları silindi.
  - Aşama 2 rastgele başlangıçtan baştan koşulur, 12 saatte bir "öğrenme var mı" kontrolüyle.
- **İkinci başlangıç:** Sürüm 2 ilk olarak 5 Aralık 01:17'de başladı. Kullanıcı yaklaşık 1 saat sonra durdurdu ve yukarıdaki izlemenin eğitime eklenmesine karar verdi; kontrol şartı değişmedi. O koşunun dosyaları silindi; yeni koşu rastgele başlangıçtan başlar.
- **Makalede:** İlk denemenin kapıda kalması ve kapının yeniden tasarlanması raporlanır (`docs/makale_deneyler.md` §4.21).
- **Değişmeyenler:** Model, veri, eğitim ayarları, bütçe, tohumlar, üretim, dinleme, H1 ve karar tablosu (§1, §2, §4–§8).
