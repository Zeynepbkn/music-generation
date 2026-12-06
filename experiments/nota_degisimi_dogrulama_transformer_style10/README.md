# nota_degisimi_dogrulama_transformer_style10

Model eğitimi yok. Bu deney ölçüm ve kör dinlemeden oluşuyor.

**Soru:** `pitch_change` (nota değişimi), daha önce hiç görmediği kesitlerde de "melodi ne kadar duyuluyor" puanını izliyor mu?

**Neden bu deney:** `pitch_change` ölçüsü `harmonik_vurmali_olcum_transformer_main` deneyinde tanımlandı. Tanım, o deneydeki 50 kesitin puanlarına bakıldıktan sonra yapıldı ve aynı kesitlerde sınandı. Bu yüzden oradaki ilişki iyimser olabilir. Ölçüyü `transformer_style10` sonuçlarında ve makalede (§4.6, Ç10) ana ölçüt olarak kullanmadan önce bağımsız kesitlerde doğrulamak gerekiyor.

**Yöntem:**
- **Parçalar:** Validation setinden her stilden 1 parça seçildi, toplam 10 parça. Hiçbiri daha önce kullanılmadı:
  - `transformer_diagnostics.py` her stilden 4 parçayı prompt olarak kullanıyor. Bu 40 parça dışarıda bırakıldı. İlk dinleme sayfasındaki 10 parça da bu 40'ın içinde.
  - Seçim seed 0 ile rastgele yapıldı. Parçanın en az 30 saniyelik token'ı olması ve iki modelde de en az bir etiketi bulunması şart.
- **Koşullar:** Her parça için 4 koşulda 30 saniyelik kesit üretildi, toplam 40 kesit.

| Koşul | Ne |
|---|---|
| `gercek_tokenler` | Parçanın ortadaki 30 saniyesinin gerçek VQ-VAE token'ları |
| `main_etiketli` | `transformer_main` en iyi checkpoint'i, parçanın etiketleriyle |
| `style10_etiketli` | `transformer_style10` en iyi checkpoint'i, parçanın stil etiketiyle |
| `style10_etiketsiz` | `transformer_style10`, etiket olmadan (CFG kapalı) |

- **Üretim ve sese çevirme:** Tanıdaki ayarların aynısı kullanıldı (CFG 3, sıcaklık 1, top-k 250, seed 0). Bütün koşullar aynı yoldan sese çevrildi: `renderer_flow_main` ardından Griffin-Lim (64 iterasyon).
- **Ölçüm:** Ayarlar ilk deneyle aynı ve değiştirilmedi: HPSS margin 1, `quiet_db` −30, `pitch_change_seconds` 0,5.
- **Dinleme:** Kesitler karışık sırada ve aynı ses seviyesinde. Her kesit için ilk deneydeki aynı üç soru soruluyor: melodi, davul, uğultu (1–5). HPSS ayrıştırma bölümü çıkarıldı, çünkü harmonik oran artık kullanılmıyor. Cevap anahtarı sayfanın dışında, `dinleme/key.csv` dosyasında.

**Başarı ölçütü (ölçüm ve dinlemeden önce yazıldı, 4 Kasım 2026):**
- **Ana ölçüt:** Üretilen 30 kesitte (3 üretim koşulu × 10 parça) Spearman ilişkisi `pitch_change ~ melodi` pozitif ve p < 0,05 çıkmalı. İlk deneyde bu değer +0,49 (n = 20, p = 0,03) çıkmıştı.
- **Ölçüt sağlanırsa:** `pitch_change`, Transformer deneylerinde melodi için ana ses ölçüsü olarak kullanılır.
- **Ölçüt sağlanmazsa:** `pitch_change` makalede yalnızca keşif amaçlı bir ölçü olarak raporlanır. Melodi kararları kulakla verilir.
- **Ek bilgi (karar vermez):**
  - `chroma_clarity ~ melodi` (+), `quiet_fraction ~ melodi` (−) ve `pitch_change ~ uğultu` (−) ilişkileri.
  - Tüm 40 kesitteki ilişkiler.
  - Gerçek token kesitleri içindeki ilişkiler. Bunlar yalnızca 10 kesit olduğu için güçsüz.
  - Kulakla model karşılaştırması: `main_etiketli` → `style10_etiketli` melodi ve uğultu farkları, eşleştirilmiş Wilcoxon, n = 10. Bu karşılaştırma, tanıdaki nota değişimi artışının (0,150 → 0,216) kulakla da duyulup duyulmadığını gösterir.

**Sınırlılıklar (baştan bilinenler):**
- Tek dinleyici var ve bu kişi aynı zamanda yazar.
- Her stilden yalnızca 1 parça var.
- Sessiz kesitlerde `pitch_change` az sayıda bloğa dayanıyor. `transformer_style10` bazı stillerde daha sessiz üretiyor.

**Çalıştırmak**
```
python src/eval/pitch_change_validation.py --config experiments/nota_degisimi_dogrulama_transformer_style10/config.yaml
python -m http.server 8601 --bind 0.0.0.0 --directory experiments/nota_degisimi_dogrulama_transformer_style10/dinleme/sayfa
python src/eval/review_harmonic_listening.py --config experiments/nota_degisimi_dogrulama_transformer_style10/config.yaml --ratings experiments/nota_degisimi_dogrulama_transformer_style10/dinleme/melodi_zeynep.csv --listener zeynep
```

**Dosyalar**
- `kesitler/`: Her koşulun kesiti (`.wav`) ve token'ları (`.npy`).
- `olcumler/kesitler.csv`: Kesit başına ölçümler.
- `olcumler/ozet.json`: Koşul başına ortalama ± std. Ayrıca seçilen ve dışarıda bırakılan parçalar.
- `dinleme/`:
  - `sayfa/`: Dinleyiciye açılan tek klasör.
  - `key.csv`: Cevap anahtarı.
  - Puanlar geldikten sonra: `ratings_<dinleyici>.csv` ve `ozet_<dinleyici>.json`.
- `code/`: Çalıştırıldığı andaki kod.

**Sonuç (4 Kasım 2026, dinleyici: zeynep, 40 kesitin hepsi, boş soru yok)**

| Koşul (10 kesit) | Nota değişimi | Ton netliği | Sessiz kare | Melodi (kulak) | Davul (kulak) | Uğultu (kulak) |
|---|---|---|---|---|---|---|
| Gerçek token'lar | 0,215 | 0,175 | 0,003 | 3,8 | 1,7 | 2,4 |
| `transformer_main` etiketli | 0,182 | 0,147 | 0,096 | 1,6 | 3,1 | 3,8 |
| `transformer_style10` etiketli | 0,183 | 0,140 | 0,090 | 1,7 | 3,3 | 3,7 |
| `transformer_style10` etiketsiz | 0,197 | 0,197 | 0,032 | 2,1 | 2,2 | 3,8 |

**1. Ana ölçüt sağlandı.** Üretilen 30 kesitte `pitch_change ~ melodi` ilişkisi ρ = +0,54 (p = 0,002). Sessizliği %10'un üstündeki 7 kesit çıkarıldığında ilişki daha da güçlü: +0,64 (n = 23, p = 0,001). Yani ilişkiyi sessiz kesitler yaratmıyor. Nota değişimi yeni kesitlerde de melodi puanını izliyor.

**2. Ton netliği en az nota değişimi kadar iyi.** Bu bulgu önceden planlanmamıştı.

| Ölçüm ~ puan (Spearman) | Beklenen | Tümü (40) | Gerçek token'lar (10) | Üretimler (30) |
|---|---|---|---|---|
| Nota değişimi ~ melodi | + | +0,47 (p = 0,002) | +0,22 | **+0,54 (p = 0,002)** |
| Ton netliği ~ melodi | + | +0,50 (p = 0,001) | +0,25 | **+0,66 (p < 0,001)** |
| Sessiz kare ~ melodi | − | −0,50 (p = 0,001) | (hepsi ≈ 0) | −0,33 (p = 0,08) |
| Harmonik oran ~ davul | − | −0,52 (p = 0,001) | −0,43 | −0,56 (p = 0,001) |
| Harmonik oran ~ melodi | + | +0,38 (p = 0,02) | +0,22 | +0,46 (p = 0,01) |
| Nota değişimi ~ uğultu | − | −0,24 (p = 0,14) | −0,51 | −0,19 (p = 0,32) |
| Spektral düzlük ~ uğultu | + | +0,16 | +0,49 | +0,09 |

- Üretimlerde iki ölçü birbirine sıkı bağlı (ρ = 0,65).
- Biri sabit tutulduğunda (kısmi sıra korelasyonu):
  - Ton netliği melodi hakkında hâlâ bilgi taşıyor: +0,48 (p = 0,007).
  - Nota değişimi ek bilgi taşımıyor: +0,13 (p = 0,48).
- İlk deneydeki "ton netliği tek notalı uğultuya kanıyor" gözlemi bu sette tekrar etmedi.
- Bu yüzden iki ölçü birlikte raporlanmalı; nota değişimi tek başına "en iyi ölçü" diye sunulmamalı.

**3. Kulakla `transformer_style10`, `transformer_main`'den iyi değil.** Aynı 10 yeni parçada:
- Melodi: 1,6 → 1,7 (p = 0,78).
- Uğultu: 3,8 → 3,7 (p = 0,89).
- Ölçümler de değişmiyor:
  - nota değişimi 0,182 → 0,183 (p = 0,49)
  - ton netliği 0,147 → 0,140
  - sessiz kare 0,096 → 0,090

Bu 10 parçada `transformer_style10` tanısındaki iki fark görünmüyor: melodi artışı (0,150 → 0,216) ve sessizlik artışı (0,003 → 0,084). `transformer_main` bu parçalarda 0,150 yerine 0,182 alıyor; yani 10 parçalık sette parçadan parçaya oynama, modeller arasındaki farktan büyük.

**Ek kontrol (aynı gün, 40 prompt):** Sonradan iki modelin tanısı stil başına 4 kesitle yeniden ölçüldü (`diagnostics/kesit4/`; `results/transformer_audio_kesit4_main_vs_style10.json`).
- Melodi farkı gerçek, ama ilk tanıdakinden küçük. İlk tanıda ölçülen 10 parça çıkarıldığında kalan 30 bağımsız prompt'ta:
  - nota değişimi 0,151 → 0,189 (p = 0,017)
  - ton netliği 0,121 → 0,172 (p = 0,023)
- Sessizlik farkı bu 30 prompt'ta anlamlı değil: 0,027 → 0,051 (p = 0,26).
- Kulakla 10 parçada fark duyulmadı. Nota değişimindeki yaklaşık 0,04'lük fark 10 parçada kulakla ayırt edilecek kadar büyük değil; iki model de gerçek token'lardan çok uzak.

**4. Melodi açığı duruyor.** Gerçek token'lardan `transformer_main` etiketli üretime geçişte melodi puanı −2,2 düşüyor (p = 0,010). Üretimlerin yalnızca 7/30'u melodide 3 ve üstü aldı; gerçek token'larda bu oran 8/10.

**5. Davul bu sette daha belirgin.** Üretimlerde davul puanı 3,1–3,3, gerçek token'larda 1,7. Fark +1,4, anlamlı değil (p = 0,08). Davul puanı 4–5 olan 15 kesitin 13'ü üretim. İlk sette davul neredeyse hep 1 aldığı için harmonik oran sınanamamıştı. Bu sette harmonik oran davul puanını beklenen yönde izliyor (üretimlerde −0,56).

**6. Etiketsiz `style10` biraz daha iyi, ama anlamlı değil.** Etiketli (CFG 3) üretime göre:
- melodi +0,4 (p = 0,36)
- davul −1,1 (p = 0,22)
- ton netliği daha yüksek, sessizlik daha az

CFG 3'ün üretimi daralttığı ihtimalini Ç7 taraması sınamalı.

**Başarı ölçütüne göre:** Ölçüt sağlandı. `pitch_change` Transformer deneylerinde melodi ölçüsü olarak kullanılabilir. Ama 2. bulgu nedeniyle ton netliğiyle birlikte raporlanmalı.

**Sınırlılıklar:**
- Tek dinleyici var ve bu kişi aynı zamanda yazar.
- Stil başına 1 parça var.
- 2., 5. ve 6. bulgular önceden planlanmamış analizler; çoklu karşılaştırma düzeltmesi yapılmadı.

Ayrıntı: `dinleme/ratings_zeynep.csv` ve `dinleme/ozet_zeynep.json`.
