# harmonik_vurmali_olcum_transformer_main

Model eğitimi yok; mevcut kesitler üzerinde yapılan bir ölçüm deneyi.

**Soru:** Dinlemede "davul gibi sesler" ve "melodi duyulmuyor" notları vardı. Vuruşlar melodiyi mi bastırıyor? Yoksa melodi ses zincirinin bir adımında mı kayboluyor? Bunu sayıyla nasıl ölçeriz?

**Yöntem:** `transformer_main`'in tanı kesitlerinden 10 validation parçası seçildi (her stilden 1). Her parçanın aynı 30 saniyesi, zincirin beş adımında ölçüldü:

| Sürüm | Ne | Nereden |
|---|---|---|
| `orijinal` | Temizlenmiş 22 kHz ses | Bu deneyde üretildi: `kesitler/orijinal/` |
| `mel_griffinlim` | Aynı sesin mel'i, Griffin-Lim ile sese çevrilmiş | Bu deneyde üretildi: `kesitler/mel_griffinlim/` |
| `gercek_tokenler` | Gerçek VQ-VAE token'ları → renderer → Griffin-Lim | `transformer_main/diagnostics/gercek_tokenler/` |
| `etiketli` | Transformer'ın parçanın etiketleriyle ürettiği token'lar | `transformer_main/diagnostics/sampling/cfg3_temp1_topk250/` |
| `etiketsiz` | Transformer'ın etiketsiz ürettiği token'lar | Aynı klasör |

Her kesit HPSS (librosa) ile harmonik (melodi, akor) ve vurmalı (davul, vuruş) kısımlara ayrıldı. Ölçümler:
- **Harmonik oran:** Harmonik kısmın enerji payı.
- **Ton netliği:** Harmonik kısmın chroma dağılımında 1 − normalize entropi; nota sınıflarının ne kadar belirgin olduğu.
- **Nota değişimi** (`pitch_change`, dinleme testinden sonra eklendi): Harmonik kısmın chroma'sı 0,5 saniyelik bloklarda ortalanıyor ve nota sınıfı dağılımının bir bloktan diğerine ne kadar değiştiği ölçülüyor. 0 tüm kesit boyunca aynı notalar, 1 her blokta tamamen yeni notalar demek. Tek notada asılı kalan bir uğultunun ton netliği yüksek çıkabilir, ama nota değişimi düşük kalır.
- **Spektral düzlük:** Sesin gürültüye benzerliği.
- **Sessiz kare oranı.**

Ayarlar `config.yaml` dosyasında.

**Sonuç (ölçüm):**

| 10 parça (ortalama) | Harmonik oran | Ton netliği | Nota değişimi | Spektral düzlük | Sessiz kare |
|---|---|---|---|---|---|
| Orijinal | 0,836 | 0,203 | 0,243 | 0,008 | 0 |
| Mel + Griffin-Lim | 0,821 | 0,201 | 0,244 | 0,010 | 0 |
| Gerçek token'lar + renderer | 0,806 | 0,200 | 0,246 | 0,009 | 0 |
| Etiketli üretim | 0,910 | 0,138 | 0,150 | 0,007 | 0,003 |
| Etiketsiz üretim | 0,887 | 0,098 | 0,137 | 0,022 | 0,075 |

- **Ses zinciri melodiyi koruyor.** Ton netliği orijinalde 0,203, gerçek token'larda 0,200.
- **Üretimde vurmalı enerji gerçeğinden az, fazla değil.** Lofi'de harmonik oran 0,47'den 0,88'e çıkıyor. Yani "davul melodiyi bastırıyor" hipotezi enerji açısından desteklenmiyor.
- **Düşen şey ton netliği:** 0,20 → 0,14 → 0,10. Üretilen ses sürekli bir uğultu gibi; HPSS bunu da harmonik sayıyor, ama içinde belirgin nota yok.
- **Nota değişimi de aynı tabloyu gösteriyor:** Zincirde 0,243 → 0,246, üretimde 0,150. Bu düşüş 10 parçada bile anlamlı (gerçek token'lar → etiketli, p = 0,014).
- **Sınırlılık:** 10 parça var. Ton netliği ve harmonik orandaki üretim farkları anlamlı değil (p = 0,08–0,23). Ayrıntı: `olcumler/ozet.json` (`chain_tests` bölümü).

**Kulakla doğrulama (3 Kasım 2026, dinleyici: zeynep, 50 kesitin hepsi):** `dinleme/sayfa/index.html` dosyasında 50 kesit karışık sırada. Her kesit için üç soru soruldu: melodi ne kadar duyuluyor, davul ne kadar baskın, uğultu ne kadar var (1–5). Cevap anahtarı sayfanın dışında, `dinleme/key.csv` dosyasında. Bir kesitte (`parca_49`) davul sorusu boş kaldı; o kesitin diğer iki puanı kullanıldı.

| Koşul (10 kesit) | Melodi | Davul | Uğultu |
|---|---|---|---|
| Orijinal | 4,9 | 1,0 | 1,2 |
| Mel + Griffin-Lim | 4,5 | 1,2 | 1,3 |
| Gerçek token'lar + renderer | 4,2 | 1,0 | 1,9 |
| Etiketli üretim | 1,7 | 1,9 | 4,1 |
| Etiketsiz üretim | 1,5 | 1,9 | 3,8 |

Aynı parçalarda komşu adımlar karşılaştırıldı (eşleştirilmiş Wilcoxon):
- Zincir adımları anlamlı fark yaratmıyor. Orijinal → mel + Griffin-Lim melodi −0,4 (p = 0,13); mel + Griffin-Lim → gerçek token'lar melodi −0,3 (p = 0,38), uğultu +0,6 (p = 0,19).
- Gerçek token'lar → etiketli üretimde melodi −2,5 (p = 0,002), uğultu +2,2 (p = 0,016), davul +0,9 (p = 0,13, anlamlı değil).
- Etiketli ile etiketsiz üretim arasında fark yok (melodi p = 0,75, uğultu p = 0,70). Bu, B6 ile uyumlu: etiketler etkisiz.

Kulağın verdiği cevaplar:
- **Melodi Transformer adımında kayboluyor.** Ölçümün söylediğini kulak da doğruluyor.
- **Asıl sorun uğultu, davul değil.** 20 üretimin 15'inde uğultu 4–5 aldı. Davul 4 alan yalnızca 3 üretim var (lofi ve other etiketli, jazz etiketsiz). "Davul melodiyi bastırıyor" açıklaması kulakla da desteklenmiyor.

Ölçümlerin puanlarla ilişkisi (Spearman). "Tümü" sütunu büyük ölçüde gerçek ile üretim arasındaki farkı yansıtıyor. Ölçümün işe yarayıp yaramadığını asıl gösteren, grup içi sütunlar:

| Ölçüm ~ puan | Beklenen | Tümü (50) | Gerçek kesitler içinde (30) | Üretimler içinde (20) |
|---|---|---|---|---|
| Nota değişimi ~ melodi | + | **+0,76** (p < 0,001) | **+0,39** (p = 0,03) | **+0,49** (p = 0,03) |
| Ton netliği ~ melodi | + | +0,62 (p < 0,001) | +0,36 (p = 0,05) | +0,46 (p = 0,04) |
| Sessiz kare ~ melodi | − | −0,69 (p < 0,001) | (hepsi 0) | −0,62 (p = 0,003) |
| Harmonik oran ~ melodi | + | −0,19 (p = 0,19) | 0,00 | +0,12 |
| Harmonik oran ~ davul | − | +0,13 (p = 0,36) | +0,14 | −0,14 |
| Spektral düzlük ~ uğultu | + | +0,17 (p = 0,22) | +0,22 | +0,12 |
| Nota değişimi ~ uğultu | − | −0,66 (p < 0,001) | −0,25 (p = 0,19) | −0,14 (p = 0,54) |

- **Nota değişimi melodiyi en iyi izleyen ölçüm.** Ton netliği de izliyor, ama tek notada asılı kalan uğultuya kanabiliyor. Örnekler: easylistening etiketli (ton netliği 0,27, melodi 1, uğultu 5, kesitin %79'unda aynı nota baskın) ve newage etiketli (0,24, melodi 2, uğultu 5). Nota değişimi bu iki kesitte düşük kalıyor (0,12–0,19).
- **Sessizlik melodiyi öldürüyor.** Üretimlerde sessiz kare oranı arttıkça melodi puanı düşüyor.
- **Harmonik oran işe yaramıyor.** Ne melodiyi ne davulu izliyor. Davul puanları neredeyse hep 1 olduğu için davul tarafı tam sınanamadı.
- **Spektral düzlük uğultuyu yakalamıyor.** Duyulan uğultu beyaz gürültü gibi değil; nota değişimi olmayan, sürekli bir ses.
- **HPSS ayrıştırmasının doğruluğu** (isteğe bağlı soru) işaretlenmedi. Harmonik oran zaten kullanılmayacağı için bu eksik sonucu değiştirmiyor.

**Sınırlılıklar:**
- Tek dinleyici var ve bu kişi aynı zamanda yazar.
- Nota değişimi aynı 50 kesitin puanlarına bakıldıktan sonra tanımlandı. Ölçümün gücü yeni kesitlerde (ör. `transformer_style10` tanısı) doğrulanmalı. Tanım tek bir parametre içeriyor (blok uzunluğu 0,5 s) ve ayarlanmadı.

**Sonuç:** Melodiyi kaybeden adım Transformer. Kaybolan şey enerji değil; nota hareketi kayboluyor. Üretim, notası değişmeyen bir uğultuya ve araya giren sessizliklere dönüşüyor. Sonraki Transformer deneylerinde izlenecek sayılar:
- nota değişimi (hedef: gerçek token'lardaki 0,25)
- ton netliği (hedef: 0,20)
- sessiz kare oranı (hedef: 0)

Bunlar `docs/quality_issues_and_fixes.md` Ç10 kapsamında tanıya eklenecek.

Puanları analiz etmek (her dinleyici için ayrı dosya yazılır):
```
python src/eval/review_harmonic_listening.py --config experiments/harmonik_vurmali_olcum_transformer_main/config.yaml --ratings experiments/harmonik_vurmali_olcum_transformer_main/dinleme/melodi_vurus_zeynep.csv --listener zeynep
```

**Dosyalar**
- `olcumler/kesitler.csv`: Kesit başına ölçümler ve kaynak dosya.
- `olcumler/ozet.json`: Koşul başına ortalama ± std ve zincirdeki komşu adımlar arasında eşleştirilmiş Wilcoxon testleri.
- `kesitler/`: Bu deneyde üretilen `orijinal` ve `mel_griffinlim` kesitleri.
- `dinleme/`: Kör dinleme sayfası (`sayfa/`) ve cevap anahtarı (`key.csv`). Ayrıca:
  - `melodi_vurus_zeynep.csv`: sayfadan indirilen ham puanlar
  - `ratings_zeynep.csv`: puanlar, ölçümlerle birleştirilmiş hâli
  - `ozet_zeynep.json`: koşul başına ortalamalar, eşleştirilmiş testler ve ilişkiler
- `code/`: Çalıştırıldığı andaki kod (`src/eval/harmonic_percussive.py`, `src/eval/review_harmonic_listening.py`).

**Yeniden çalıştırmak:** `python src/eval/harmonic_percussive.py --config experiments/harmonik_vurmali_olcum_transformer_main/config.yaml`

İlgili belgeler: `docs/quality_issues_and_fixes.md` B9 ve Ç10, `docs/makale_deneyler.md` §4.6.
