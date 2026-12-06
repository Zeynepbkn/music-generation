# Ses Kalitesi Sorunları ve Çözüm Önerileri

Bu dosya, dinleme sırasında fark edilen bozuklukları, ölçülen nedenlerini ve önerilen çözümleri bir arada tutar.

Plan: Önce sıfırdan eğitilen temel sistem (VQ-VAE → Flow Matching renderer → Transformer) hiçbir değişiklik yapılmadan tamamlanacak. Ardından aşağıdaki çözümlerle ikinci bir eğitim yapılacak ve iki sistem karşılaştırılacak. Bu dosyadaki çözümler henüz **uygulanmadı**.

Tüm sayılar 299 parçalık validation setinden gelir; aksi belirtilen yerler ayrıca yazılmıştır. Test setine dokunulmadı.

## Ölçümlerin anlamı

| Ölçüm | Ne söyler | İyi değer |
|---|---|---|
| L1 (dB) | Üretilen mel ile gerçek mel arasındaki ortalama fark | Düşük |
| Melodi (chroma korelasyonu) | Notalar ve armoni korunmuş mu | 1'e yakın |
| Zamansal detay (frame change ratio) | Sesin kareden kareye değişimi korunmuş mu; 1'in altı yumuşamış, bulanık ses demektir | 1'e yakın |

## Bozukluklar

| No | Bozukluk (dinleme) | Nerede | Ölçülen neden | Durum |
|---|---|---|---|---|
| B1 | Sürekli mekanik bir bas sesi; tizler ve melodi duyulmuyor | İlk VQ-VAE (`ema`, `vqvae`) | Saniyede 108 bit ile çok dar bir bilgi kanalı; melodi skoru 0,31–0,55 | RVQ ile büyük ölçüde çözüldü |
| B2 | Ses boğuk, uzaktan geliyor, ağır çekim gibi | VQ-VAE dekoderi, en iyi modelde de | Dekoder hızlı değişimleri ortalayıp yumuşatıyor; zamansal detay 0,45 | Renderer ile çözüldü |
| B3 | Çok sesli müzikte bazı sesler kayboluyor; tek piyano kadar temiz değil | VQ-VAE dekoderi (`rvq4_x4_main`) | Enstrüman sayısı arttıkça melodi skoru hafifçe düşüyor | **Açık** |
| B4 | Ses buğulu, bulanık; 22 kHz kopya temizken mel'den geri dönen ses bozuluyor | Tüm çıktılar, gerçek mel dahil | Griffin-Lim | **Açık** |
| B5 | Renderer notalardan biraz sapıyor (dinlemede fark edilmedi, yalnızca ölçümde görüldü) | Flow Matching renderer | Melodi skoru 0,82'den 0,75'e düştü | **Açık** |
| B6 | Etiketler üretimi yönlendirmiyor; istenen stil ne olursa olsun benzer müzik çıkıyor | Transformer (`transformer_main`) | Başka stilin etiketleri kaybı kendi etiketlerinden daha çok düşürüyor; etiket kazancı %0,5 | **Açık** |
| B7 | Üretimlerde müzikal yapı yok: uğultu, gürültü, seyrek vuruşlar, sessizlik; çoğu jazz/lofi'ye benziyor | Transformer üretimi | Gerçeğe göre %35 daha az kod, 7–20 kat daha fazla ardışık aynı token; kör dinlemede müzikalite 1,6–2,0'a karşı 4,4 | **Açık** |
| B8 | Transformer eğitim verisini ezberliyor | Transformer eğitimi | Validation kaybı 12.000. adımdan sonra düşmedi; eğitim kaybı 5,05'ten 3,95'e indi | **Açık** |

### B1 – Mekanik bas, melodi yok

İlk modellerde tek bir 1024 kodluk kod kitabı ve ×8 zaman sıkıştırması vardı; bu saniyede yalnızca yaklaşık 108 bit demek. Tizlerin eksikliği ölçümle doğrulanmadı: ana modelin tiz bant seviyesi gerçek sese çok yakın (2–5 kHz'de -24,6 dB'ye karşı -24,1 dB, 5–10 kHz'de -34,3 dB'ye karşı -33,8 dB; 4 örnekle ölçüldü). Ayrıca 86 Hz uğultu ve 10,8 Hz nabız hipotezi ölçümle reddedildi.

| Model | Bit/s | L1 | Melodi | Zamansal detay |
|---|---|---|---|---|
| Tek kod kitabı (`ema`, 8.000 adım) | 108 | 5,09 dB | 0,31 | 0,37 |
| Tek kod kitabı (`vqvae`, 50.000 adım) | 108 | 4,70 dB | 0,55 | 0,36 |
| RVQ ×8 (8.000 adım) | 431 | 4,21 dB | 0,63 | 0,43 |
| RVQ ×4 (8.000 adım) | 861 | 3,79 dB | 0,71 | 0,49 |
| RVQ ×4 ana model (150.000 adım) | 861 | 3,00 dB | 0,83 | 0,47 |

Uygulanan çözüm: 4 seviyeli Residual VQ ve ×4 zaman sıkıştırması. Dinleme sırası (`ema` en kötü, `rvq4_x4_main` en iyi) ölçümlerle aynı. RVQ ×4 ile ×8 arasında dinlemede fark duyulmadı, ölçümde ×4 öndeydi.

### B2 – Boğuk ve ağır çekim hissi

Uzun eğitim melodiyi düzeltti, ama zamansal detay 8.000 adımda da 150.000 adımda da yaklaşık %48'de kaldı. Nedeni, L1/MSE ile eğitilen dekoderin olası sesler arasında ortalama alması. Bu yüzden notalar doğru gelse de ses yumuşamış ve bulanık duyuluyor.

Kayıt dışı denemeler:
- Kareden kareye fark kaybı (`delta_weight`): L1 3,78 dB'den 3,75 dB'ye, zamansal detay 0,49'dan 0,48'e değişti. Anlamlı bir fark yok, kapatıldı.

Uygulanan çözüm: VQ-VAE dekoderi yerine aynı token'larla eğitilen Flow Matching renderer.

| Aynı token'lar | L1 | Melodi | Zamansal detay |
|---|---|---|---|
| VQ-VAE dekoderi | 3,22 dB | 0,82 | 0,45 |
| Flow Matching renderer | 4,49 dB | 0,75 | 0,99 |

Dinlemede renderer çıktısı gerçek mel'e benziyor, dekoder ise kötü bulundu. Renderer'ın L1 değerinin yüksek olması beklenir; üretken model ayrıntıyı birebir kopyalamaz, benzerini üretir.

Not: Dekoderin L1 değeri burada 3,00 yerine 3,22 dB. Bunun nedeni, token'ların tam parçadan örtüşen pencerelerle çıkarılması; zamanlama hatası değil.

### B3 – Çok sesli müzikte kaybolan sesler

| Grup (ana VQ-VAE) | Parça | Sanatçı | Melodi | L1 |
|---|---|---|---|---|
| Yalnızca piyano etiketli | 30 | 15 | 0,85 | 2,84 dB |
| 2 veya daha fazla enstrüman etiketli | 95 | 25 | 0,82 | 2,97 dB |

- Enstrüman sayısı ile melodi skoru arasında zayıf bir ters ilişki var (Spearman ρ = -0,21, p = 0,008, n = 161).
- Türlere göre classical en iyi (0,90), chillout, ambient ve electronic daha zayıf (yaklaşık 0,80).

Bu kanıt sınırlı:
- 299 parçanın 138'inde enstrüman etiketi yok.
- Aynı sanatçının birden fazla parçası olduğu için p değerleri olduğundan güçlü görünüyor.
- Dinlemede duyulan kayıp, sayılardaki farktan büyük; ölçümlerimiz tek tek kaybolan enstrümanları tam yakalamıyor.

Olası neden: Saniyede 861 bitlik alanı aynı anda çalan seslerin paylaşması. Bu bir hipotez, test edilmedi. Renderer, token'larda hiç kalmamış bir sesi aslına uygun geri getiremez; en fazla benzerini uydurur.

### B4 – Griffin-Lim buğusu

Dinleme sonucu: aynı 10 saniyelik kesitler arasında 22 kHz kopya temiz geliyor, mel'den Griffin-Lim ile geri dönen ses buğulanıyor. Dosyalar: `experiments/veri_kontrolleri/kalite_basamaklari/`.

Bu, sorunun 11 kHz sınırında değil, mel'den sese dönüşte olduğunu gösteriyor. Mel, sesin faz bilgisini tutmaz ve 128 banda sıkıştırılmıştır. Griffin-Lim önce mel'den yaklaşık bir spektrum çıkarır, sonra fazı tahmin eder. Her iki adım da metalik, yankılı ve buğulu bir ses bırakır.

Önceki ölçüm: 10 parçada, 64 iterasyonla mel L1 1,53 dB.

Bu bozukluk tüm çıktıları etkiliyor: gerçek mel, VQ-VAE dekoderi ve renderer. Bu yüzden iki sistemi karşılaştırırken ikisinde de aynı vocoder kullanılmalı.

### B5 – Renderer'ın nota sapması

Renderer'ın melodi skoru dekoderden düşük (0,75'e karşı 0,82; parçaların %95'inde). Dinlemede bu fark edilmedi; büyük olasılıkla küçük kaymalar Griffin-Lim buğusunun altında kalıyor. Vocoder eklendiğinde fark duyulur hale gelebilir.

### Transformer ölçümleri

B6–B8'deki sayılar `src/eval/transformer_diagnostics.py` ile `best.pt` (26.000. adım) üzerinde ölçüldü. Her validation parçasının başından, ortasından ve sonundan birer pencere (1.024 token sütunu, yaklaşık 47 sn) alındı. Ölçülen kayıp (5,420), eğitim sırasında kaydedilen en iyi validation kaybıyla (5,419) tutarlı.

| Ölçüm | Ne söyler | İyi değer |
|---|---|---|
| Kayıp | Modelin gerçek token'ları ne kadar iyi tahmin ettiği (cross-entropy, nat) | Düşük |
| Etiket kazancı (`cond_gain`) | Etiketsiz kayıp − kendi etiketleriyle kayıp; etiketlerin ne kadar işe yaradığı | Pozitif ve büyük |
| Etiket özgüllüğü (`tag_specificity`) | Başka stilin etiketleriyle kayıp − kendi etiketleriyle kayıp; etiketin stile özgü bilgi taşıyıp taşımadığı | Pozitif ve büyük |
| Kod kullanımı ve entropi | Üretilen parçada kod kitabının ne kadarının kullanıldığı | Gerçek parçaya yakın |
| Tekrar oranı | Ardışık aynı token ve tekrarlanan 4'lü token dizisi oranı | Gerçek parçaya yakın |
| Stil yoklaması | Üretilen parçanın seviye 0 kod dağılımının en yakın olduğu stil (train setindeki stil profillerine Jensen-Shannon uzaklığı) | Yüksek |

### B6 – Etiketler etkisiz

| Koşul (299 parça) | Kayıp |
|---|---|
| Kendi etiketleri | 5,420 |
| Etiketsiz | 5,446 |
| Başka stilden bir parçanın etiketleri | 5,415 |

- Etiket kazancı 0,027 nat (yaklaşık %0,5). Etiket özgüllüğü -0,005 ± 0,081, yani sıfırdan ayırt edilemiyor.
- 299 parçanın 138'inde yanlış stilin etiketleri, doğru etiketlerden daha düşük kayıp veriyor. 66 parçada kendi etiketleri etiketsizden kötü.
- Model "etiket var" bilgisine küçük bir tepki veriyor, ama hangi stilin istendiğini kullanmıyor.
- Etiket kazancı en yüksek lofi (0,063) ve jazz (0,044) stillerinde. Soundtrack ve "other" stillerinde sıfır ya da negatif.
- Eğitim sırasında da etiket kazancı en fazla 0,05'e çıktı (`experiments/transformer_main/curves/val_curves.csv`).

Olası nedenler (test edilmedi):
- Jamendo etiketleri gürültülü ve tutarsız; parça başına ortalama 4,8 etiket var ve aynı etiket farklı stillerde geçiyor.
- Eğitimde etiketlerin %30'u tek tek, %15 ihtimalle de tamamı düşürülüyor. Bu, zaten zayıf olan sinyali daha da zayıflatıyor olabilir.
- Token'lar daha çok yerel ses ayrıntısını taşıyor. Stil yoklaması gerçek parçalarda bile ancak %38 doğruluk veriyor (şans %10). Yani seviye 0 kod dağılımı stili yalnızca zayıf biçimde yansıtıyor.

### B7 – Dar ve tekrarlı üretim

Her stilden 4 validation parçasının etiketleriyle 30 saniyelik parçalar üretildi (CFG 3, sıcaklık 1, top-k 250). Karşılaştırma için aynı parçaların ortasından aynı uzunlukta gerçek kesitler kullanıldı.

| 40 parça | Gerçek | Etiketli üretim | Etiketsiz üretim |
|---|---|---|---|
| Kod kullanımı (seviye 0) | 0,31 | 0,20 | 0,19 |
| Normalize entropi (seviye 0) | 0,79 | 0,65 | 0,65 |
| Ardışık aynı token | %0,8 | %5,4 | %7,0 |
| Tekrarlanan 4'lü dizi | %0,2 | %4,5 | %5,2 |
| Stil yoklaması (şans %10) | %38 | %17,5 | %7,5 |

- Üretim gerçeğe göre yaklaşık %35 daha az kod kullanıyor ve kısa döngüleri 7–20 kat daha sık tekrarlıyor.
- İstenen stilden bağımsız olarak etiketli üretimlerin 33/40'ı jazz ya da lofi profiline en yakın çıkıyor. Etiketsiz üretimlerde bu oran da 33/40.
- Etiketli ve etiketsiz üretim arasındaki stil farkı (7 ve 3 doğru) 40 örnekte anlamlı değil. Stil yoklaması kaba bir ölçüm; yalnızca büyük farkları gösterebilir.
- Dosyalar: `experiments/transformer_main/diagnostics/gercek_tokenler/` ve `experiments/transformer_main/diagnostics/sampling/cfg3_temp1_topk250/` (her stil için `uretilen` ve `etiketsiz`).

**Kör dinleme (3 Kasım 2026, 1 dinleyici, 30 kesit):**
- Gerçek ile üretilen 30'da 27 doğru ayırt edildi. Müzikalite: gerçek 4,4, etiketli 2,0, etiketsiz 1,6.
- **Kısa döngü tekrarı duyulmadı;** 20 üretimin yalnızca 1'inde işaretlendi. Notlarda bunun yerine uğultu, "yağmur çiselemesi gibi" gürültü, yalnızca davul benzeri vuruşlar ve uzun sessizlikler var. Üç etiketsiz kesitte sürenin %19–27'si sessiz.
- Bu yüzden ardışık aynı token ölçümü "döngü" değil, büyük olasılıkla "durağan ses" (uğultu, sessizlik) olarak okunmalı.
- Müzikalite, kod çeşitliliğiyle (ρ = 0,52) ve sessizlikle (ρ = -0,50) ilişkili görünüyor. Bu analiz önceden planlanmamıştı; Bonferroni düzeltmesinden sonra anlamlı değil.
- Ayrıntı: `docs/makale_deneyler.md` §4.5, `experiments/transformer_main/listening/transformer_main_cfg3_temp1_topk250_seed0/`.

Olası nedenler (test edilmedi): B6 nedeniyle model en sık gördüğü stile kayıyor (jazz train setinin %26'sı). Top-k ve CFG dağılımı daraltıyor olabilir. B8'deki ezberleme de çeşitliliği azaltabilir.

### B8 – Ezberleme

| Adım | Eğitim kaybı | Validation kaybı |
|---|---|---|
| 12.000 | 5,05 | 5,467 |
| 26.000 (en iyi) | 4,40 | 5,419 |
| 42.000 (erken durdurma) | 3,95 | 5,465 |

Validation kaybı 12.000. adımdan sonra 5,42–5,48 arasında kaldı; eğitim kaybı düşmeye devam etti. Model 2.310 eğitim parçasını ezberlemeye başlıyor. Seviye kayıpları ince ayrıntıya doğru artıyor (4,52 / 5,44 / 5,70 / 6,01). Son seviye tamamen rastgele tahmine (ln 1024 = 6,93) yakın.

### B9 – Melodi zincirin hangi adımında kayboluyor? (harmonik/vurmalı ölçümü)

Soru: Dinlemede "davul gibi sesler" ve "melodi duyulmuyor" notları vardı. Vuruşlar melodiyi mi bastırıyor, yoksa melodi ses zincirinin bir adımında mı kayboluyor?

Yöntem: 10 validation parçasının (her stilden 1) aynı 30 saniyesi, zincirin her adımında ölçüldü. Her kesit HPSS (librosa) ile harmonik (melodi, akor) ve vurmalı (davul, vuruş) kısımlara ayrıldı.
- **Harmonik oran:** Harmonik kısmın enerji payı.
- **Ton netliği:** Harmonik kısmın chroma dağılımında 1 − normalize entropi; nota sınıflarının ne kadar belirgin olduğu.
- **Nota değişimi** (dinleme testinden sonra eklendi): Harmonik kısmın 0,5 saniyelik bloklardaki nota sınıfı dağılımının bir bloktan diğerine ne kadar değiştiği. 0 hep aynı notalar, 1 her blokta yeni notalar demek.
- **Spektral düzlük:** Sesin gürültüye benzerliği.
- **Sessiz kare oranı.**

Kör dinleme testinde aynı 50 kesit karışık sırayla dinlendi ve her kesite üç soruda 1–5 puan verildi: melodi ne kadar duyuluyor, davul ne kadar baskın, uğultu ne kadar var. Dinleyici zeynep, 3 Kasım 2026.

| 10 parça (ortalama) | Harmonik oran | Ton netliği | Nota değişimi | Spektral düzlük | Sessiz kare | Melodi (kulak) | Davul (kulak) | Uğultu (kulak) |
|---|---|---|---|---|---|---|---|---|
| Orijinal (22 kHz) | 0,836 | 0,203 | 0,243 | 0,008 | 0 | 4,9 | 1,0 | 1,2 |
| Mel + Griffin-Lim | 0,821 | 0,201 | 0,244 | 0,010 | 0 | 4,5 | 1,2 | 1,3 |
| Gerçek token'lar + renderer | 0,806 | 0,200 | 0,246 | 0,009 | 0 | 4,2 | 1,0 | 1,9 |
| Etiketli üretim | 0,910 | 0,138 | 0,150 | 0,007 | 0,003 | 1,7 | 1,9 | 4,1 |
| Etiketsiz üretim | 0,887 | 0,098 | 0,137 | 0,022 | 0,075 | 1,5 | 1,9 | 3,8 |

- **Ses zinciri melodiyi koruyor.** Orijinalden gerçek token'lara kadar ton netliği yalnızca 0,203'ten 0,200'e iniyor. Harmonik oranın mel + Griffin-Lim adımında düşmesi istatistiksel olarak anlamlı (p = 0,002), ama düşüş küçük (−0,015).
- **Üretimde vurmalı enerji gerçeğinden fazla değil, az.** Harmonik oran 0,81'den 0,91'e çıkıyor. En açık örnek lofi: 0,47'den 0,88'e. "Davul melodiyi bastırıyor" hipotezi enerji açısından desteklenmiyor.
- **Düşen şey ton netliği:** Gerçek token'larda 0,20, etiketli üretimde 0,14, etiketsiz üretimde 0,10. 10 stilin 7'sinde etiketli üretim, aynı parçanın gerçek token'larından daha düşük. En büyük düşüşler soundtrack (0,32 → 0,07), lofi (0,26 → 0,06) ve chillout (0,24 → 0,05).
- **Kulak da aynı yeri gösteriyor.** Zincir adımlarında melodi puanı 4,9'dan 4,2'ye iniyor, ancak hiçbir adımın etkisi anlamlı değil. Gerçek token'lardan etiketli üretime geçişte melodi −2,5 (p = 0,002), uğultu +2,2 (p = 0,016). Etiketli ve etiketsiz üretim arasında fark yok (p = 0,70–0,75), bu da B6 ile uyumlu.
- **Asıl sorun uğultu, davul değil.** 20 üretimin 15'inde uğultu 4–5 puan aldı. Davul puanı 4 olan yalnızca 3 üretim var. Davul artışı (+0,9) anlamlı değil (p = 0,13).
- **Hangi ölçüm kulağı izliyor (Spearman, grup içinde):**

  | Ölçüm ~ puan | Gerçek kesitler içinde (30) | Üretimler içinde (20) |
  |---|---|---|
  | Nota değişimi ~ melodi | +0,39 (p = 0,03) | +0,49 (p = 0,03) |
  | Ton netliği ~ melodi | +0,36 (p = 0,05) | +0,46 (p = 0,04) |
  | Sessiz kare ~ melodi | (hepsi 0) | −0,62 (p = 0,003) |
  | Harmonik oran ~ melodi | 0,00 | +0,12 |
  | Spektral düzlük ~ uğultu | +0,22 | +0,12 |

  - Melodiyi en iyi izleyen ölçüm **nota değişimi**; 50 kesitin tamamında ρ = +0,76. Ton netliği de melodiyi izliyor, ama notası değişmeyen bir uğultuya kanabiliyor. Örnekler: easylistening etiketli (ton netliği 0,27, melodi 1, uğultu 5) ve newage etiketli (0,24, melodi 2, uğultu 5).
  - **Harmonik oran ve spektral düzlük** kulağı izlemiyor, bu yüzden ölçüm olarak bırakılıyor.
  - **Nota değişimi tek başına anlamlı ayırıyor.** Zincirde 0,243 → 0,246, üretimde 0,150. Bu düşüş 10 parçada bile anlamlı (p = 0,014), oysa ton netliğindeki düşüş anlamlı değildi.
- **Yorum:** Üretilen ses enerji bakımından sürekli ve HPSS onu harmonik sayıyor. Ama notalar zaman içinde ilerlemiyor: ses tek bir tonda asılı kalan bir uğultu, araya da sessizlikler giriyor. "Davul gibi" sesler bu uğultunun içinde tek tük duyulan vuruşlar ve seyrek görülüyor.
- **Sınırlılıklar:**
  - 10 parça ve tek dinleyici var; dinleyici aynı zamanda yazar.
  - Nota değişimi, puanlara bakıldıktan sonra tanımlandı. Yeni kesitlerde (ör. `transformer_style10` tanısı) doğrulanmalı.
  - Ton netliği armoninin karmaşıklığına da bağlı: gerçek jazz kesitinde bile 0,10.
  - HPSS ayrıştırmasının doğruluğu kulakla işaretlenmedi. Harmonik oran kullanılmadığı için bu eksik sonucu değiştirmiyor.

Sonuç (ölçüm ve kulakla doğrulandı): Melodi ses zincirinde değil, Transformer'ın ürettiği token'larda kayboluyor. Kaybolan şey enerji değil, nota hareketi. Çözüm Transformer tarafında aranmalı: Ç7, Ç8, Ç9 ve daha fazla veri. Ç1–Ç3 bu soruna ikincil. Uğultuyu kesmek için vocoder ya da renderer değiştirmek işe yaramaz, çünkü gerçek token'lar aynı zincirden geçince uğultu 1,9'da kalıyor.

Dosyalar: `experiments/harmonik_vurmali_olcum_transformer_main/`
- `olcumler/kesitler.csv`: parça başına ölçümler
- `olcumler/ozet.json`: ortalamalar ve eşleştirilmiş testler
- `dinleme/`: kör dinleme sayfası, cevap anahtarı ve puanlar (`ratings_zeynep.csv`, `ozet_zeynep.json`)

## Çözüm önerileri

| No | Öneri | Çözdüğü bozukluk | Yeniden eğitim | Durum |
|---|---|---|---|---|
| Ç1 | Sıfırdan eğitilmiş Vocos vocoder | B4, dolaylı olarak hepsi | Yalnızca vocoder | Bitti (8 Kasım 2026, `experiments/vocos_main`): kör dinlemede Griffin-Lim'e karşı 25 / 12 / 3 kesit (p = 0,00003); varsayılan vocoder |
| Ç2 | 8 seviyeli RVQ + quantizer dropout | B3 | VQ-VAE, renderer, Transformer | Önerildi |
| Ç3 | Çoklu ölçekli mel kaybı (VQ-VAE) | B3 | VQ-VAE ve sonrası | Önerildi |
| Ç4 | Token koşulu için Classifier-Free Guidance | B5 | Renderer | Önerildi |
| Ç5 | Daha fazla örnekleme adımı | B5 | Yok | Önerildi |
| Ç6 | Dinleme için -14 LUFS'a seviye ayarı | Kısık ses algısı | Yok | Önerildi |
| Ç7 | Örnekleme ayarlarının taranması | B7 | Yok | Bitti. Ölçümde top-k kapalı → nota değişimi gerçek seviyede, sessizlik ≈ 0. Kulakla anlamlı fark yok (melodi 1,5 → 1,75–1,95, p ≥ 0,10); taban ayar kaldı |
| Ç8 | Açık stil koşulu ve daha az etiket düşürme | B6, B7 | Transformer | Kısmen işe yaradı: `transformer_style10` (yalnızca stil koşulu). Stil yoklaması 0,175 → 0,400, nota değişimi 0,150 → 0,216; sessizlik arttı, `tag_specificity` ≈ 0 |
| Ç9 | Ezberlemeye karşı düzenlileştirme | B8, dolaylı olarak B7 | Transformer | Önerildi |
| Ç10 | Nota değişimi, ton netliği ve sessizliği Transformer tanısına eklemek | B9 (ölçüm) | Yok | Uygulandı (4 Kasım 2026): `transformer_diagnostics.py` → `sampling/<ayar>/audio.csv` ve `metrics.json` içinde `audio` |

### Ç1 – Sıfırdan Vocos vocoder (B4)

- **Ne:** Griffin-Lim yerine mel'den doğrudan ses üreten bir ağ. Vocos (Siuzdak, 2023) faz ve genliği birlikte tahmin eder, sonra ters STFT ile ses üretir. Bu yüzden HiFi-GAN türü vocoder'lardan daha hızlıdır.
- **Eğitim:** Train setindeki gerçek mel ve ses çiftleriyle, rastgele başlatılarak. Çoklu çözünürlüklü mel kaybı ve ayırıcılar (BigVGAN, 2022) kullanılır. Önceden eğitilmiş model kullanılmaz, bu yüzden "sıfırdan" kuralına uyar.
- **Neden ilk:** Token modellerinden bağımsızdır. Bir kez eğitilir ve hem dekoderin hem renderer'ın çıktısına aynı şekilde takılır, bu yüzden karşılaştırma adil kalır.
- **Ölçüm:** Validation parçalarında 22 kHz kopya ile çoklu çözünürlüklü STFT farkı, mel L1, ve 22 kHz / Griffin-Lim / vocoder dinleme karşılaştırması.
- **Risk:** Süresi ölçülmedi, kısa bir denemeyle tahmin edilecek. GAN eğitimi kararsız olabilir.
- **Dinleme kanıtı (7 Kasım 2026, `experiments/veri_kontrolleri/ses_kalitesi_dinleme/`):**
  - 27 gerçek train parçasında Griffin-Lim (gerçek mel'den), 22 kHz hâline göre 16 parçada (%59) daha boğuk ya da bulanık bulundu.
  - 22 kHz'e çevirmenin payı 10/27 (%37) ve bu ikisi birbirinden bağımsız.
  - Ç1 bu yüzden öncelikli.
  - 11 kHz bant sınırı ayrı bir sorun; vocoder onu çözmez.
- **Ön adım (eğitim gerektirmez):** Griffin-Lim iterasyonunu 64'ten 256'ya çıkarıp farkı ölçmek. Bu yalnızca vocoder'ın ne kadar fark yarattığını göstermek için bir referanstır, çözüm değildir.

### Ç2 – 8 seviyeli RVQ ve quantizer dropout (B3)

- **Ne:** RVQ seviyesini 4'ten 8'e çıkarmak. Bit hızı saniyede 861'den 1.722 bit'e çıkar ve aynı anda çalan sesler için daha fazla yer kalır.
- **Quantizer dropout** (SoundStream, DAC): Eğitimde rastgele sayıda seviye kullanılır. Böylece ilk 4 seviye tek başına da anlamlı kalır ve Transformer gerekirse daha az seviyeyle çalışabilir.
- **Ölçüm:** Melodi skorunun enstrüman sayısına göre dağılımı (B3 tablosu) ve çok sesli örneklerin dinlenmesi.
- **Risk:** Transformer'ın tahmin edeceği token sayısı iki katına çıkar; delay pattern bunu yönetir ama eğitim zorlaşır. Önce 8.000 adımlık kısa denemelerle 4 ve 8 seviye karşılaştırılmalı.

### Ç3 – Çoklu ölçekli mel kaybı (B3)

- **Ne:** VQ-VAE'nin kaybını yalnızca tek ölçekte değil, farklı zaman ve frekans çözünürlüklerinde hesaplamak (Improved RVQGAN / DAC, 2023).
- **Beklenti:** Bastırılan ayrıntılar daha ağırlıklı cezalandırılır. Yalnızca hipotez; B2'deki delta kaybı da benzer bir fikirdi ve işe yaramadı.
- **Ölçüm:** Ç2 ile aynı.

### Ç4 – Token koşulu için Classifier-Free Guidance (B5)

- **Ne:** Renderer eğitiminde token koşulunu %10 oranında düşürüp, örneklemede koşullu ve koşulsuz tahmini birleştirmek (Ho ve Salimans, 2022). Guidance ölçeği 1,5–3 aralığında validation ile seçilir.
- **Beklenti:** Renderer token'lara daha sadık kalır ve melodi skoru artar.
- **Ölçüm:** Melodi skoru dekoderin 0,82 değerine yaklaşmalı, ama zamansal detay 0,99'dan düşmemeli.
- **Risk:** Yüksek guidance sesi sertleştirip yeniden yapaylaştırabilir.

### Ç5 – Daha fazla örnekleme adımı (B5)

- **Ne:** Heun örnekleyicide 12 adım yerine 24 veya 32 adım.
- **Ölçüm:** Ç4 ile aynı. Eğitim gerektirmediği için Ç4'ten önce denenir.

### Ç6 – Dinleme için ses seviyesi (kısık ses algısı)

- **Ne:** Eğitim verisi -20 LUFS'a ayarlı; YouTube yaklaşık -14 LUFS. Yalnızca dinleme dosyaları -14 LUFS'a getirilir, eğitime dokunulmaz.
- **Neden:** Daha kısık ses kulağa daha zayıf gelir. Karşılaştırılan tüm dosyalar aynı seviyede olmalı, aksi halde daha yüksek olan "daha iyi" duyulur.

### Ç7 – Örnekleme ayarlarının taranması (B7)

- **Ne:** Mevcut modelle CFG (1,5 / 3 / 5), sıcaklık (1,0 / 1,1 / 1,2) ve top-k (250 / kapalı) değerlerini taramak.
- **Neden ilk:** Eğitim gerektirmez. Tekrarın ne kadarının örneklemeden, ne kadarının modelden geldiğini ayırır.
- **Ölçüm:** B7 tablosu. Kod kullanımı, entropi ve tekrar oranı gerçek değerlere yaklaşmalı, stil yoklaması düşmemeli. Kör dinlemeye göre müzikaliteyle en çok ilişkili görünenler kod kullanımı ve sessiz kare oranı; en iyi ayarlar yeniden kör dinleme setiyle (`make_blind_listening.py --sampling <ayar>`) dinlenmeli.
- **Nasıl çalıştırılır:** Taranacak değerler `configs/sampling_sweep.yaml` içinde (3 × 3 × 2 = 18 ayar, ayar başına 40 parça × 30 sn). `python src/eval/sampling_sweep.py` her ayarı `experiments/transformer_main/diagnostics/sampling/<ayar>/` klasörüne yazar ve hepsini `sampling_sweep.csv` tablosunda toplar. Kullanılan config de oraya kopyalanır. Yarıda kalırsa yeniden çalıştırmak yeterli; biten ayarlar atlanır. Tek bir ayar için: `python src/eval/transformer_diagnostics.py --parts generation --cfg-scale 1.5 --temperature 1.1 --top-k 0`.
- **Risk:** Yüksek sıcaklık tekrarı azaltır ama gürültülü, tutarsız müzik üretebilir. Mutlaka dinlenmeli.
- **Ölçüm sonucu (`transformer_style10`, 24 ayar, 40 prompt; `experiments/transformer_style10/diagnostics/kesit4/sampling_sweep.csv`):**
  - Top-k'yı kapatmak nota değişimini 0,195'ten 0,23–0,26'ya çıkarıyor; gerçek token'lar 0,251.
  - Sessizlik 0,059'dan yaklaşık 0,01'e iniyor, 4'lü tekrar yok oluyor.
  - Ton netliği değişmiyor.
  - Sıcaklık 1,1–1,2'de kod kullanımı gerçeği aşıyor (0,38–0,43'e karşı 0,31).
  - CFG 1–1,5 stil takibini bozuyor.
  - Ayrıntı: `docs/makale_deneyler.md` §4.4.
- **Kulakla kontrol (5 Kasım 2026, `experiments/ornekleme_dinleme_transformer_style10/`, 20 parça × 3 ayar):**
  - Melodi: taban 1,50; CFG 3 top-k kapalı 1,75 (p = 0,096); CFG 5 top-k kapalı 1,95 (p = 0,133).
  - Uğultu: 4,75 / 4,65 / 4,40.
  - Önceden yazılan ölçüt sağlanmadı; taban ayar kaldı.
- **Sonuç:** Ç7, B7'deki tekrarı ve sessizliği ölçümde gideriyor, ama kulakla duyulan uğultu ve melodi eksikliği örneklemeden gelmiyor. Çözüm modelde aranmalı: Ç9, veri miktarı ya da Ç2.

### Ç8 – Açık stil koşulu ve daha az etiket düşürme (B6, B7)

- **Ne:** Manifest'teki 10 sınıflı `style` alanını ayrı bir koşul token'ı olarak eklemek. Bu alan veri seçiminden geldiği için etiketlerden daha tutarlı. Etiketler yanında kalır. CFG için stil koşulu da %15 ihtimalle düşürülür. Tek tek etiket düşürme oranı %30'dan %10'a iner.
- **Beklenti:** Etiket özgüllüğü belirgin biçimde pozitif olur ve üretim istenen stile kayar.
- **Ölçüm:** Etiket kazancı, etiket özgüllüğü ve stil yoklaması (B6, B7). Kontrol olarak: stil token'ı yanlış verildiğinde kayıp belirgin biçimde artmalı.
- **Alternatif:** Stil dengesini artırmak (`style_balance_power` 0,5'ten 1,0'a). Jazz örneklemedeki ağırlığını kaybeder. Ama lofi az parçaya rağmen sık tahmin edildiği için tek başına yetmeyebilir.
- **Risk:** Stil yoklaması gerçek parçalarda bile %38'de kalıyor. Token'lar stili zayıf taşıyorsa koşul güçlense de sınırlı fark görülebilir. Bu durumda sorun Transformer'da değil token temsilinde demektir; Ç2 ile birlikte değerlendirilmeli.
- **Sonuç (`transformer_style10`, 4 Kasım 2026):** Koşul olarak yalnızca 10 stil etiketi kullanıldı; etiket düşürme yok, %15 tamamen koşulsuz. Etiketlerin yanında ayrı bir stil token'ı eklenmedi.
  - Etiketli üretimin stil yoklaması 0,175'ten 0,400'e çıktı (McNemar p = 0,012). Bu, gerçek token'ların değerine (0,375) eşit.
  - Nota değişimi 0,150'den 0,216'ya çıktı (10 parçanın 9'unda, p = 0,014).
  - Kod çeşitliliği gerçeğe yaklaştı; 4'lü tekrar yarıya indi.
  - Öğretmen zorlamalı `tag_specificity` hâlâ sıfırdan ayırt edilemiyor (0,006, p = 0,42): koşulun etkisi kayıpta değil, CFG'li üretimde görünüyor.
  - Yeni sorun sessizlik: etiketli üretimde sessiz kare oranı 0,003'ten 0,084'e çıktı, en çok soundtrack ve newage kesitlerinde.
  - **Kulakla kontrol (`nota_degisimi_dogrulama_transformer_style10`):** 10 yeni parçada melodi puanı `transformer_main` 1,6, `style10` 1,7 (p = 0,78). Kulakla fark duyulmadı.
  - **40 prompt ile yeniden ölçüm (`diagnostics/kesit4/`):**
    - Nota değişimi 0,151 → 0,195 (p = 0,001), ton netliği 0,125 → 0,172 (p = 0,011).
    - İlk 10 parça çıkarıldığında artış sürüyor (+0,038, p = 0,017).
    - Sessizlik artışı kararsız: ilk 10 parça çıkarılınca anlamlı değil.
  - **Sonuç:** Ç8 stil takibini düzeltti ve melodi ölçümlerini gerçek token'lara olan açığın yaklaşık %40'ı kadar yükseltti. Ama fark 10 parçada kulakla duyulmuyor; üretimin melodi puanı hâlâ 1,7, gerçek token'larınki 3,8. Sonraki Transformer denemeleri `transformer_style10` koşuluyla yapılır. Ayrıntılar: `experiments/transformer_style10/README.md`.

### Ç9 – Ezberlemeye karşı düzenlileştirme (B8)

- **Ne:** Dropout'u 0,1'den 0,2'ye çıkarmak, ya da daha küçük bir model (ör. 8 katman). Veri artırma olarak token düzeyinde başka bir şey yapılmıyor; rastgele pencere kırpma zaten var.
- **Ölçüm:** Validation kaybı ve eğitim–validation farkı. Önce 12.000 adımlık kısa denemelerle karşılaştırılır; temel modelde validation kaybı bu noktada yerleşmişti.
- **Risk:** Ezberleme azalsa bile validation kaybı aynı kalabilir. Bu durumda darboğaz model değil veri miktarıdır (2.310 parça).

### Ç10 – Nota değişimi, ton netliği ve sessizliği Transformer tanısına eklemek (B9)

- **Ne:** Nota değişimi, ton netliği ve sessiz kare oranını `transformer_diagnostics.py` dosyasının üretim istatistiklerine eklemek. Böylece Ç7 taraması ve her yeni Transformer deneyi bu sayılarla otomatik olarak ölçülür. Harmonik oran ve spektral düzlük eklenmeyecek, çünkü kulağı izlemedikleri görüldü (B9).
- **Neden:** Şu anki ölçümler (kod kullanımı, tekrar, stil yoklaması) token düzeyinde. "Melodi duyulmuyor" sorununu doğrudan ölçen bir sayı yoktu. B9'un dinleme testinde, gerçek ve üretilen kesitlerin her birinde kendi içinde, melodi puanını en iyi izleyen ölçümler nota değişimi (ρ = +0,39 / +0,49) ve ton netliği (+0,36 / +0,46) çıktı. Üretimlerde sessiz kare oranı melodi puanıyla ters yönde ilişkili (−0,62).
- **Ön koşul (karşılandı):** Kör dinleme testinde ton netliği ve melodi puanı arasında beklenen yönde bir ilişki çıktı. Nota değişimi bu testten sonra tanımlandığı için, ilk yeni tanıda (`transformer_style10`) küçük bir dinlemeyle yeniden kontrol edilmeli.
- **Uygulama:** Ölçüm kodu `src/eval/audio_measures.py` dosyasında; B9 deneyi de aynı kodu kullanıyor. Tanı, dinleme kesitlerini (her stilden 1) ölçüp `audio.csv` dosyasını yazıyor ve `metrics.json` dosyasına `audio` bölümünü ekliyor. Var olan kesitleri yeniden üretmeden ölçmek için: `python src/eval/transformer_diagnostics.py --checkpoint <ckpt> --parts audio`. `transformer_main` için çıkan sayılar B9 ile birebir aynı.
- **Yeni kesitlerde doğrulama (4 Kasım 2026, `experiments/nota_degisimi_dogrulama_transformer_style10/`):** Dinlemeden önce yazılan ölçüt sağlandı: üretimlerde nota değişimi ~ melodi için ρ = +0,54 (p = 0,002, n = 30). Ton netliği de melodiyi izliyor (+0,66). Ton netliği sabit tutulunca nota değişiminin ek katkısı kalmıyor. Bu yüzden ikisi birlikte raporlanır. Harmonik oran bu sette davul puanını izledi (−0,56); davul bir sorun olarak raporlanacaksa bu ölçüm de eklenmeli.
- **Kesit sayısı (düzeltildi, 4 Kasım 2026):** Tanı önceden stil başına yalnızca 1 kesit ölçüyordu (10 kesit). Bu sayı modelleri karşılaştırmaya yetmiyordu:
  - `transformer_style10` tanısında melodi artışı 0,150 → 0,216 çıkmıştı; 40 prompt'ta bu 0,151 → 0,195'e düştü.
  - 10 yeni parçalık dinleme setinde artış hiç görünmedi.

  `--wavs-per-style` varsayılanı artık 4 (40 kesit). İki modeli karşılaştırmak için `python src/eval/compare_transformer_audio.py` kullanılıyor: aynı prompt'lar üzerinde eşleştirilmiş test yapıyor.
- **Hedefler (gerçek token'lardaki değerler):**
  - nota değişimi ≈ 0,25
  - ton netliği ≈ 0,20
  - sessiz kare oranı ≈ 0

### Önerilmeyenler

- **44,1 kHz'e geçmek:** 22 kHz kopya dinlemede temiz bulundu, yani 11 kHz sınırı bozukluğun nedeni değil. Geçiş tüm önbelleğin ve modellerin yeniden üretilmesini gerektirir.
- **Stereo:** Jamendo kaynağı tek kanal olduğu için mümkün değil.
- **GAN kaybını VQ-VAE'ye eklemek:** B2'yi renderer zaten çözdü; araştırma sorusunu karıştırır.

## İkinci eğitimin planı

1. **Temel sistem:** Önce temel sistem (Transformer dahil) değişmeden tamamlanır ve sonuçları `experiments/<deney>/` altına kaydedilir. *(3 Kasım 2026'da tamamlandı; Transformer 42.000. adımda erken durdu, en iyi model 26.000. adım.)*
2. **Ç6, Ç5 ve Ç7:** Eğitim gerektirmeyenler önce denenir.
3. **Ç1 (vocoder):** Ayrı eğitilir ve iki sisteme de takılır. Farkın Ç1'den mi yoksa token tarafından mı geldiği böylece ayrılabilir.
4. **Ç4 (CFG):** Renderer yeniden eğitilir.
5. **Ç8 ve Ç9:** Mevcut token'larla kısa Transformer denemeleri. Hangisinin hangi farkı yarattığını ayırmak için ayrı ayrı denenir.
6. **Ç2 ve Ç3:** Önce kısa denemeler; iyi olan seçilirse VQ-VAE, renderer ve Transformer yeniden eğitilir. Transformer yeniden eğitilirken 5. adımda kazanan ayarlar kullanılır.

Kurallar:
- Her adım tek tek ölçülür ve bir öncekiyle karşılaştırılır; böylece hangi farkın hangi çözümden geldiği makalede gösterilebilir.
- Diğer her şey aynı kalır: veri, split, seed, validation parçaları, ölçümler.
- Model seçimi yalnızca validation ile yapılır.
- Test seti en sonda bir kez, temel ve iyileştirilmiş sistem için birlikte kullanılır.
- FAD önceden eğitilmiş bir embedding modeli gerektirir. Yalnızca değerlendirmede kullanılabilir, ama önce kullanıcı onayı gerekir.

## Kaynak dosyalar

- VQ-VAE sonuçları: `results/vqvae_run_summary.csv`, `experiments/<koşu>/diagnostics/tracks.csv`
- Çok seslilik analizi: `experiments/vqvae_rvq4_x4_main/diagnostics/polyphony_analysis.csv` (`peaks` sütunu çok sesliliği ölçmüyor, kullanılmamalı)
- Renderer karşılaştırması: `experiments/renderer_flow_main/diagnostics/tracks.csv`
- Harmonik/vurmalı ölçümü (B9): `experiments/harmonik_vurmali_olcum_transformer_main/olcumler/`
- Transformer eğitim eğrileri: `experiments/transformer_main/curves/train_curves.csv`, `experiments/transformer_main/curves/val_curves.csv`
- Transformer tanısı: `experiments/transformer_main/diagnostics/`
  - `metrics.json` ve `tracks.csv`: öğretmen zorlamalı kayıplar (özet, stil bazında, parça başına)
  - `sampling/<ayar>/metrics.json` ve `generated.csv`: o örnekleme ayarıyla üretim karşılaştırması; ayarlar `metrics.json` içinde kayıtlı
  - `sampling_sweep.csv` ve `sampling_sweep.yaml`: Ç7 taramasının tablosu ve kullanılan değerler
- Tek tek üretilen parçalar (`src/generate/generate_track.py` ve `app/studio.py`): `experiments/<deney>/generated/<ad>/info.json` her parçanın etiketlerini, seed'ini, CFG, sıcaklık, top-k ve checkpoint adımını kaydeder.
- Dinleme dosyaları: `experiments/vqvae_rvq4_x4_main/diagnostics/`, `experiments/renderer_flow_main/diagnostics/`, `experiments/veri_kontrolleri/kalite_basamaklari/`, `experiments/transformer_main/diagnostics/`
