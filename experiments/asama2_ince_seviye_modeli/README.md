# 2. aşama: ince seviye modeli (kabadan inceye modelin ikinci yarısı)

**Durum:** Bırakıldı (9 Kasım 2026). Ara kontrol eşiği sağlanmadı, kurala uyularak durduruldu. Ayrıntılar "Denemeler" bölümünde. Ön kayıtlı karar kuralı bu klasörde duruyor ve yerine kurulan modelde de geçerli: `../asama2_nedensel_ince_seviye_modeli/`.

## Hangi soruna çözüm arıyor?

Bugünkü sistemin ürettiği müzikte melodi zayıf. Kaba seviye testinde (`../kaba_seviye_testi_transformer_style10/`) melodi puanları (1–5) şöyleydi:

| | Puan |
|---|---|
| gerçek (4 seviye gerçek) | 3,60 |
| kaba gerçek (0. seviye gerçek, 1–3 bugünkü model) | 2,75 |
| üretilen (her şeyi bugünkü model üretti) | 1,75 |

Kaybın yaklaşık %46'sı (0,85 puan), 0. seviye gerçek olduğu hâlde ince seviyeler üretilirken oluşuyor. Bu deney o kısmı hedefliyor. Kalan %54 (0. seviyenin üretimi) 1. aşamanın konusu.

## Tasarım kararları ve dayanakları

| Karar | Neden | Dayanak (dosya / sonuç) |
|---|---|---|
| Kabadan inceye, iki aşamalı model | 0. seviye gerçek olunca melodi puanı +1,0 arttı (p = 0,008) | `../kaba_seviye_testi_transformer_style10/README.md`, "Sonuç" |
| Önce 2. aşama | Gerçek 0. seviye verilerek 1. aşamadan bağımsız test edilebiliyor; boyamanın kalitesi ayrı ölçülür | Aynı test: "kaba gerçek" hâli bu ölçümün eski modeldeki karşılığı (2,75) |
| Çift yönlü (bidirectional) dikkat | Bugünkü model ince seviyeyi doldururken 0. seviyenin yalnızca geçmişini görüyor. Kaba gerçek hâlinde ton netliği gerçekten düşük çıktı (0,167 / 0,188, p = 7·10⁻⁶): ince seviyeler tonu bulanıklaştırıyor | `../kaba_seviye_testi_transformer_style10/olcumler/ozet.json` |
| Maskeleyip doldurma (MaskGIT / SoundStorm) | Çift yönlü bir modelle örnekleme yapmanın yerleşik yolu. Önce en emin token'lar yerleşir, kalanlar onlara uyarak tahmin edilir | SoundStorm (Borsos ve ark., 2023), MaskGIT (Chang ve ark., 2022) |
| Seviye seviye doldurma, adımlar 16/8/4 | Alt seviye üsttekinden daha fazla yapı taşıyor (validation kayıpları 5,42 / 5,67 / 5,97), en çok adımı ona veriyoruz. SoundStorm da kaba seviyeye daha çok adım veriyor | `../transformer_style10/train.log`, 44.000. adım |
| Boyut, optimizer, batch, pencere eski modelle aynı (42,0 M / 43,1 M parametre, 47,6 sn) | Fark kapasiteden değil tasarımdan gelsin | `../transformer_style10/config.yaml` |
| Stil koşulu, %15 koşulsuz | Eski modelle aynı koşul (10 stil). Koşulsuz mod, sonradan CFG denemek için açık kalıyor | `../transformer_style10/README.md` |
| Büyüyen train seti (2.635 parça, 176,5 sa) | En güncel veri; validation ve test mühürlü kaldığı için karşılaştırma bozulmuyor | `../veri_kontrolleri/jamendo_ethno_dinleme/README.md` |
| Kararı dinleme veriyor, ölçümler destek | Kaba seviye testinde ölçümler kulağı izlemedi (ρ ≈ 0,1) | `../kaba_seviye_testi_transformer_style10/README.md`, "Ölçümler kulağı izlemedi" |

Karar kuralı ve test parçalarının seçimi, eğitim başlamadan önce `on_kayit_karar_kurali.md` dosyasına yazıldı. Dosyanın SHA-256 özeti `train.log`'un başında duruyor; böylece kuralın sonuçlar görüldükten sonra değiştirilmediği gösterilebiliyor.

## Denemeler

**1. deneme (RoPE ve evrişim yok): öğrenmedi, durduruldu.**
- 2.350 adımda validation kaybı 6,925, yani tekdüze tahmin (ln 1024 = 6,931).
- Gizli konumlarda kayıp, seviyenin tamamı gizliyken de aynıydı. Model görünen bağlamı hiç kullanmıyordu.
- Teşhis: `teshis/README.md`. İnce seviyenin bilgisi yerel 0. seviyede ya da komşu karelerde değil, parçanın içindeki tekrarlarda. Model, parçada benzer bir anı bulup kopyalamayı öğrenmeli; bunun için göreli konum bilgisi gerekiyor.
- Çıktılar: `deneme1_rope_yok_takildi/`.

**2. deneme: RoPE ve girişte 5 karelik evrişim eklendi.** Başka hiçbir ayar değişmedi.
- 3.000 adımlık kısa denemede validation kaybı 6,894'e indi. Gizli konumlar, tamamen gizli hâlden iyi tahmin edilmeye başladı (2. seviye 6,896 / 6,909). Yani model bağlamı kullanmaya başladı, ama yavaş.
- **Ara kontrol (adım 10.000'den önce yazıldı):**
  - 10.000. adımda 1. seviye validation kaybı 6,5'in altında değilse bu tasarım bırakılır.
  - Yerine, soldan sağa çalışan ama 0. seviyenin geleceğini de gören bir model denenir.
  - Karşılaştırma için: eski model 1. seviyede 4.000. adımda 6,31'e, 10.000. adımda 5,49'a inmişti.
  - Bu kontrol yalnızca eğitimin devam edip etmeyeceğini belirler; ön kayıtlı karar kuralını değiştirmez.
- **Ara kontrolün sonucu: eşik sağlanmadı.**
  - 10.000. adımda 1. seviye kaybı **6,697** çıktı (eşik 6,5).
  - Eğitim o anda durdurulmadı, çünkü log kontrol edilmedi. Bu, yazılı kuraldan bir sapma.
  - Durum 16.000. adımda fark edildi. O noktada kayıp hızlanarak düşüyordu: 6,697 → 6,585 → 6,462 → 6,303 (her 2.000 adımda).
  - **Karar (9 Kasım 2026, kullanıcı):** Yazılı kurala uyuldu. Eğitim 28.200. adımda durduruldu ve bu tasarım bırakıldı.
  - Durdurulduğunda validation kaybı (28.000. adım): 1. seviye 5,621, 2. seviye 5,680, 3. seviye 5,894. Hâlâ düşüyordu. Eski model 5,42 / 5,67 / 5,97'de kalmıştı. Ancak iki model farklı görev çözdüğü için bu kayıplar doğrudan karşılaştırılamaz.
  - `checkpoints/best.pt` (28.000. adım) saklanıyor. Sonradan bu modelle yapılacak her şey "keşif amaçlı" diye etiketlenecek; karar kuralına girmeyecek.
  - Yerine kurulan model: `../asama2_nedensel_ince_seviye_modeli/`.

## Model

- `src/models/fine_filler.py`, `src/train/train_fine_filler.py`, `configs/fine_filler.yaml`.
- Girdi: 4 seviyenin token'ları, kare başına embedding'lerin toplamı. Gizli konumlarda MASK token'ı var. Başa iki önek eklenir: stil etiketi ve "hangi seviye dolduruluyor" bilgisi.
- 12 katman, dim 512, 8 kafa, **nedensel maske yok**. Her seviye için ayrı çıkış katmanı.
- **Eğitim:** Her batch için bir seviye k (1–3) seçilir.
  - k'dan alttaki seviyeler gerçek, üsttekiler tamamen gizli.
  - k'nın cos(u·π/2) kadarı gizlenir (u rastgele).
  - Kayıp yalnızca k'nın gizli konumlarında hesaplanır.
- **Validation:** Her validation parçasının başı, ortası ve sonu (897 pencere). Maskeler sabit seed'le üretilir, her validation'da aynı kalır.
  - `levels`: rastgele gizlenen konumlarda seviye başına kayıp. Best checkpoint bunların ortalamasıyla seçilir.
  - `full_mask`: seviyenin tamamı gizliyken kayıp (en zor durum, örneklemenin ilk adımı).
  - `accuracy`: gizli konumlarda doğru token oranı.

## Dosyalar

| Dosya / klasör | İçerik |
|---|---|
| `on_kayit_karar_kurali.md` | Eğitimden önce yazılan karar kuralı ve test protokolü |
| `config.yaml`, `config_resolved.yaml` | Ayarlar; resolved olanda git hash'i ve stil listesi |
| `code/` | Eğitim başladığındaki `src/` ve `configs/` kopyası |
| `train.log` | Her eğitim ve validation satırı, saat damgalı. Başta ön kaydın özeti |
| `konsol_cikti.txt` | Eğitimin terminal çıktısı (uyarılar dahil) |
| `curves/train_curves.csv`, `curves/val_curves.csv` | Kayıp eğrileri; seviye başına kayıp, full-mask kayıp ve doğruluk |
| `checkpoints/best.pt`, `checkpoints/last.pt` | En iyi ve son checkpoint |
| `samples/gercek_referans/` | 4 validation parçasının gerçek hâli (jazz, ambient, classical, lofi) |
| `samples/step_XXXXXXX/<stil>_<parça>_kaba_gercek_yeni_model.wav` | O adımda: 0. seviye gerçek, 1–3 yeni model |
| `olcumler/` | Eğitimden sonra: eski / yeni / gerçek ölçüm karşılaştırması (parça bazında CSV ve özet JSON) |
| `kesitler/<stil>_<no>_{gercek,eski,yeni}.wav` | Ölçülen ve dinlenen 30 sn'lik kesitler, adlarıyla |
| `dinleme/sayfa/`, `dinleme/cevap_anahtari.json`, `dinleme/puanlar.csv` | Kör dinleme sayfası, hangi harfin hangi hâl olduğu, puanların |
| `dinleme/sonuc.json` | Ön kayıtlı analiz: farklar, Wilcoxon p, karar |

## Sonuç

Eğitim bitince eklenecek.
