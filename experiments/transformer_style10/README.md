# transformer_style10

**Soru:** `transformer_main` etiketleri takip etmeyi öğrenmedi. Koşul yalnızca parçanın 10 ana stilinden biri olursa (`genre:ambient`, `genre:jazz` …) model bu koşulu takip etmeyi öğrenebiliyor mu?

**Neden bu deney:** `transformer_main`'deki 141 etiketin çoğu seyrek ve gürültülü. Çalgı etiketi parçaların yalnızca %62'sinde var ve etiketler pencere düzeyinde değil, parça düzeyinde verilmiş. Stil etiketi ise her parçada var; her stilin eğitim setinde yaklaşık 130–600 parçası bulunuyor. Model bu koşulda da stili takip etmezse sorun etiketlerde değil, veri miktarında ya da koşullama yöntemindedir.

**`transformer_main`'den farkı:** Yalnızca koşullama değişti.
- `data.condition: style`: Her parçaya tek bir etiket veriliyor, `genre:<stil>`.
- `data.tag_drop_prob: 0.0`: Tek etiketle 0,3 bırakılsaydı pencerelerin yaklaşık %40'ı etiketsiz kalırdı; `transformer_main`'de bu oran yaklaşık %15'ti. Etiketsiz pencere oranını aynı tutmak için yalnızca `null_condition_prob: 0.15` kullanılıyor.
- `train.sample_prompts`: Örnekler stil etiketleriyle üretiliyor (jazz, ambient, electronic, classical).
- Model boyutu, veri, bölmeler, öğrenme hızı, seed ve erken durdurma aynı.

**Ölçümler** (yalnızca doğrulama seti):
- `tag_specificity`: Yanlış stil verildiğinde kaybın ne kadar arttığı. Ana ölçüt bu; `transformer_main`'de −0,005 çıkmıştı.
- `cond_gain`: `transformer_main`'de 0,027.
- Üretilen parçaların stil yoklaması doğruluğu: `transformer_main`'de etiketli üretimde 0,175; şans düzeyi 0,10.
- İstenirse yeni bir kör dinleme seti.

**Başarı ölçütü:** `tag_specificity` sıfırdan belirgin şekilde büyük çıkmalı ve stil doğruluğu şans düzeyinin anlamlı şekilde üstünde olmalı.

**Çalıştırmak**
```
python src/train/train_transformer.py --config experiments/transformer_style10/config.yaml
python src/eval/transformer_diagnostics.py --checkpoint experiments/transformer_style10/checkpoints/best.pt
```

**Eğitim:** 3 Kasım 2026, 21:23 – 4 Kasım 2026, 02:01. En iyi doğrulama kaybı 44.000. adımda (5,381); 60.000. adımda erken durdurmayla bitti (8 doğrulamada iyileşme yok). Eğriler: `curves/`.

**Sonuç (doğrulama seti; tanı 4 Kasım 2026).** Ayarlar: CFG 3, sıcaklık 1, top-k 250. Stil başına 4 istem (40 istem). Ses ölçümleri her stilden 1 kesitte (10 kesit), `transformer_main` ile aynı parçalarda.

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

**Başarı ölçütüne göre:**
- Stil doğruluğu ölçütü sağlandı: şansın ve `transformer_main`'in anlamlı biçimde üstünde.
- `tag_specificity` ölçütü sağlanmadı.

Yani model stili öğrendi, ama bu öğretmen zorlamalı kayıpta görünmüyor; üretimde görünüyor.

**Kulakla kontrol (4 Kasım 2026, `experiments/nota_degisimi_dogrulama_transformer_style10/`):** Tanıda kullanılmamış 10 yeni validation parçasında iki model kör dinlemede karşılaştırıldı.
- Melodi puanları neredeyse aynı: `transformer_main` 1,6, bu model 1,7 (p = 0,78).
- Ölçümler de aynı: nota değişimi 0,182 / 0,183, sessiz kare 0,096 / 0,090.

**40 prompt ile yeniden ölçüm (4 Kasım 2026, `diagnostics/kesit4/`):** Yukarıdaki ses ölçümleri stil başına tek kesitten alınmıştı. Bu yüzden iki model stil başına 4 kesitle, aynı 40 prompt üzerinde yeniden ölçüldü. Karşılaştırma eşleştirilmiş Wilcoxon testiyle yapıldı (`results/transformer_audio_kesit4_main_vs_style10.json`).

| Etiketli üretim, 40 prompt | `transformer_main` | Bu model | p | Gerçek token'lar |
|---|---|---|---|---|
| Nota değişimi ↑ | 0,151 | **0,195** (29/40 parçada yüksek) | 0,001 | 0,251 |
| Ton netliği ↑ | 0,125 | **0,172** | 0,011 | 0,196 |
| Sessiz kare ↓ | **0,021** | 0,059 | 0,020 | 0,004 |

- **Melodi ölçümlerindeki artış gerçek.** İlk tanıda ölçülen 10 parça çıkarıldığında da sürüyor: nota değişimi +0,038 (p = 0,017), ton netliği +0,052 (p = 0,023). Gerçek token'lara olan açığın yaklaşık %40'ı kapanmış.
- **Etiketsiz üretimde de artış var:** nota değişimi 0,144 → 0,177 (p = 0,003).
- **Sessizlik artışı kararsız.** 40 prompt'ta anlamlı, ama ilk 10 parça çıkarılınca anlamlı değil (p = 0,26). Artışın büyük kısmı ilk tanının soundtrack ve newage kesitlerinden geliyor.
- **Kulakla fark duyulmadı.** 10 yeni parçalık kör dinlemede melodi puanı 1,6 / 1,7 (p = 0,78). Artış ölçülebilir, ama 10 parçada kulakla ayırt edilecek kadar büyük değil; iki model de gerçekten çok uzak (3,8).

**Dosyalar:**
- `diagnostics/metrics.json` ve `diagnostics/tracks.csv`: öğretmen zorlamalı ölçümler
- `diagnostics/sampling/cfg3_temp1_topk250/`:
  - `generated.csv`: token ölçümleri
  - `audio.csv`: ses ölçümleri
  - `metrics.json`: özet
  - dinleme kesitleri
- `diagnostics/gercek_tokenler/`: gerçek token kesitleri
