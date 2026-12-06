# 2. aşama, ikinci tasarım: soldan sağa ince seviye modeli, 0. seviyenin tamamını görerek

**Durum:** Bitti. Eğitim 9 Kasım 2026, kör dinleme 16 Kasım 2026. Sonuç: fark gösterilemedi (yeni − eski = −0,05, p = 0,83).

## Neden bu model?

**Amaç** önceki tasarımla aynı: 0. seviye (melodinin taslağı) doğru olduğu hâlde ince seviyeler üretilirken kaybolan melodiyi geri kazanmak. Kaba seviye testinde bu kayıp 0,85 puandı (3,60 → 2,75). Bkz. `../kaba_seviye_testi_transformer_style10/`.

**Önceki tasarım bırakıldı.** Çift yönlü maskeli model (`../asama2_ince_seviye_modeli/`) eğitimden önce yazılan ara kontrolü geçemedi. Kurala uyularak durduruldu (9 Kasım 2026).

**Bu tasarımın dayanakları:**

| Karar | Neden | Dayanak |
|---|---|---|
| İnce seviyeler soldan sağa üretilir | İnce seviyenin bilgisi parçanın kendi içindeki tekrarlarda: model parçada benzer bir anı bulup kopyalıyor. Soldan sağa model bunu hızlı öğreniyor (eski model 10.000. adımda 1. seviyede 5,49). Maskeli model yavaş öğrendi (10.000. adımda 6,70). | `../asama2_ince_seviye_modeli/teshis/README.md`; `../transformer_style10/train.log` |
| 0. seviyenin **tamamı** görülür (geçmiş ve gelecek) | Eski model ince seviyeyi doldururken 0. seviyenin yalnızca geçmişini görüyordu. Melodinin nereye gittiğini bilmiyordu ve ton bulanıklaştı. | `../kaba_seviye_testi_transformer_style10/olcumler/ozet.json` (ton netliği 0,167 / 0,188, p = 7·10⁻⁶) |
| 0. seviye için çift yönlü kodlayıcı (4 katman, RoPE ve 5 karelik evrişim) | Kodlayıcı yalnızca 0. seviyeyi okuyor; göreli konum ve komşu kareler gerekli. | Maskeli modelde RoPE ve evrişim eklenince öğrenme başladı (`../asama2_ince_seviye_modeli/README.md`) |
| Toplam 12 blok (4 kodlayıcı + 8 çözücü), 42,0 M parametre; optimizer, batch ve pencere eski modelle aynı | Fark kapasiteden değil tasarımdan gelsin. Eski model 43,1 M. | `../transformer_style10/config.yaml` |
| Örnekleme: CFG 3, sıcaklık 1,0, top-k 250 | Eski modelle aynı ayarlar; karşılaştırmada fark yalnızca tasarımda kalsın. | `on_kayit_ek_degisiklik.md` |

## Model

- **Kod:** `src/models/fine_causal.py`, `src/train/train_fine_causal.py`, `configs/fine_causal.yaml`.
- **Kodlayıcı:** Penceredeki 0. seviye token'ları (47,6 sn) üzerinde çift yönlü dikkat.
- **Çözücü:** 1–3. seviyeler, eski modeldeki gibi gecikmeli düzende (gecikmeler 0, 1, 2), nedensel dikkatle. 1. seviyenin f. karesinin tahmin edildiği girişe, kodlayıcının f. kare çıktısı eklenir.
- **Kontrol:** Eğitimdeki ve üretimdeki hesap aynı token'lar için aynı sonucu veriyor (en büyük fark 2·10⁻⁶). Çözücü 1–3. seviyelerin geleceğini görmüyor.
- **Validation:** Eski modelinkiyle aynı (her validation parçasının başı, ortası ve sonu; öğretmen zorlaması). Bu yüzden seviye başına kayıplar eski modelin 5,42 / 5,67 / 5,97 değerleriyle doğrudan karşılaştırılabilir. Tek fark: bu model 0. seviyenin geleceğini de görüyor.

## Ön kayıt

- **Asıl karar kuralı:** `../asama2_ince_seviye_modeli/on_kayit_karar_kurali.md`. Değişmedi.
- **Ek:** `on_kayit_ek_degisiklik.md`. Yalnızca "yeni" modelin tanımını ve örnekleme ayarlarını günceller.
- İki dosyanın SHA-256 özeti `train.log`'un başında.
- Bu modelde ara kontrol yok. Eğitim, eski modeldeki gibi erken durdurmayla biter (8 validation boyunca iyileşme yoksa).

## Dosyalar

| Dosya / klasör | İçerik |
|---|---|
| `on_kayit_ek_degisiklik.md` | Ön kayıt eki |
| `config.yaml`, `config_resolved.yaml`, `code/` | Ayarlar ve eğitim başladığındaki kod |
| `train.log`, `konsol_cikti.txt` | Eğitim kaydı |
| `curves/train_curves.csv`, `curves/val_curves.csv` | Kayıp eğrileri (seviye başına) |
| `checkpoints/best.pt`, `checkpoints/last.pt` | En iyi ve son checkpoint |
| `samples/gercek_referans/`, `samples/step_XXXXXXX/<stil>_<parça>_kaba_gercek_yeni_model.wav` | Eğitim sırasında dinleme örnekleri |
| `kesitler/<stil>_<no>_{gercek,eski,yeni}.wav` | Test kesitleri |
| `olcumler/kesitler.csv`, `olcumler/ozet.json` | Destek ölçümleri |
| `dinleme/sayfa/`, `dinleme/cevap_anahtari.json`, `dinleme/puanlar.csv`, `dinleme/sonuc.json` | Kör dinleme ve ön kayıtlı analiz |

## Sonuç

### Eğitim (9 Kasım 2026, 01:32–07:17)

- 60.000 adımın sonuna kadar gitti (erken durma tetiklenmedi). En iyi checkpoint 56.000. adımda: validation kaybı 5,374.
- Validation'da seviye başına kayıp (nat), aynı ölçümle:

| Seviye | Eski model (`transformer_style10`, 0. seviyenin yalnızca geçmişi) | Bu model (0. seviyenin tamamı) | Fark |
|---|---|---|---|
| 1 | 5,42 | 5,03 | −0,39 |
| 2 | 5,67 | 5,39 | −0,28 |
| 3 | 5,97 | 5,70 | −0,27 |

- Yorum: 0. seviyenin geleceğini görmek ince seviyeleri daha iyi tahmin ettiriyor. Ama bu fark iki şeyi birlikte içeriyor: tasarım ve büyüyen train seti (2.310 → 2.635 parça). Ayrıca daha düşük kayıp kulakta daha iyi melodi demek değil. Karar ön kayıtlı kör dinlemeyle verilecek.
- 12.000. adıma kadar öğrenme yavaştı (6,0'ın üstü), sonra hızla düştü: 14.000. adımda 1. seviye 5,52.

### Kör dinleme

- 9 Kasım 2026: 40 grubun kesitleri (`kesitler/`, 120 dosya), destek ölçümleri (`olcumler/`) ve dinleme sayfası hazırlandı. Eski ve yeni kesitler aynı checkpoint ayarlarıyla üretildi; yeni = 56.000. adım.
- Destek ölçümleri dinlemeden önce dinleyiciye gösterilmedi; sonuçla birlikte yorumlanacak.
- Dinleme 16 Kasım 2026'da bitti (40 grup, tek dinleyici). Analiz: `python src/eval/fine_filler_comparison.py --analyse` → `dinleme/sonuc.json`.

| | Gerçek | Eski | Yeni |
|---|---|---|---|
| Melodi puanı (ortalama) | 3,58 | 2,45 | 2,40 |

- **Yeni − eski: −0,05** (13 yüksek, 10 eşit, 17 düşük; Wilcoxon p = 0,83).
- İkisi de gerçeğin belirgin altında: yeni −1,18, eski −1,13 (p < 0,0001).
- Destek ölçümleri (`olcumler/ozet.json`): nota değişimi yenide düşük (0,219; eski 0,241; gerçek 0,258; p = 3·10⁻⁷); ton netliği farksız (0,180 / 0,190, p = 0,06); log-STFT uzaklığı yenide çok az küçük (0,703 / 0,713, p = 0,01).
- Stil başına ortalamalar `sonuc.json`'da (stil başına 4 grup; karar için kullanılmaz).

## Karar

**Ön kayıtlı kurala göre: fark gösterilemedi.** 1. aşamaya geçilmedi; durulup nedeni incelenecek.

- Validation kaybındaki 0,3–0,4 nat iyileşme kulakta melodiye dönüşmedi.
- "İnce seviyeler 0. seviyenin geleceğini görmediği için melodi kayboluyor" hipotezi desteklenmedi.
- Daha fazla veri (+%13) ve yeni tasarım birlikte de fark yaratmadığı için veri/tasarım karışıklığını ayırmak için eski modeli yeniden eğitmeye gerek kalmadı.
