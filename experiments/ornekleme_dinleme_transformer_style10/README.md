# ornekleme_dinleme_transformer_style10

Model eğitimi ve yeni üretim yok; bu deney yalnızca kör dinlemeden oluşuyor.

**Soru:** Ç7 taramasında öne çıkan örnekleme ayarları, şimdiye kadar her deneyde kullanılan ayardan (CFG 3, sıcaklık 1, top-k 250) kulakla daha mı iyi?

**Neden bu deney:** `transformer_style10` üzerinde Ç7 taraması yapıldı. 24 ayar, 40 prompt üzerinde ölçüldü (`experiments/transformer_style10/diagnostics/kesit4/sampling_sweep.csv`). Top-k'yı kapatmak:
- nota değişimini 0,195'ten 0,23–0,26'ya, yani gerçek token'ların seviyesine (0,251) çıkarıyor
- sessizliği 0,059'dan yaklaşık 0,01'e indiriyor
- 4'lü tekrarı yok ediyor

Ama ton netliği hiçbir ayarda artmıyor. Sıcaklık yükseldikçe kod kullanımı gerçeği aşıyor. Yani nota değişimindeki artışın bir kısmı melodi değil, rastgelelik olabilir. `nota_degisimi_dogrulama_transformer_style10` deneyinde ton netliği, melodi puanını nota değişiminden daha iyi açıklamıştı. Bu yüzden karar kulakla verilecek.

**Koşullar:** Sıcaklık hepsinde 1. Daha yüksek sıcaklıklar, kod kullanımını gerçeğin belirgin biçimde üstüne çıkardığı için seçilmedi.

| Koşul | Ayar | Taramada (40 prompt): stil / kod kullanımı / nota değişimi / ton netliği / sessizlik |
|---|---|---|
| `cfg3_topk250` (taban) | CFG 3, top-k 250 | 0,40 / 0,259 / 0,195 / 0,172 / 0,059 |
| `cfg3_topk0` | CFG 3, top-k kapalı | 0,38 / 0,355 / 0,240 / 0,173 / 0,009 |
| `cfg5_topk0` | CFG 5, top-k kapalı | 0,45 / 0,333 / 0,231 / 0,178 / 0,009 |
| *Gerçek token'lar* | | *0,38 / 0,307 / 0,251 / 0,196 / 0,004* |

**Kesitler:**
- Kaynak: taramanın kendi render'ları (`diagnostics/kesit4/sampling/<ayar>/`). Yeniden üretim yapılmadı.
- Parça seçimi: Taramadaki 40 prompt'tan önceki dinleme sayfalarında kullanılan parçalar çıkarıldı. Kalanlardan seed 0 ile her stilden 2 parça seçildi, toplam 20 parça.
- Her parça 3 ayarda var: 60 kesit, 30'ar saniye.
- Kesitler karışık sırada ve aynı ses seviyesinde. Sorular öncekilerle aynı: melodi, davul, uğultu (1–5).
- Gerçek kesit eklenmedi. Dinleyiciye hepsinin model üretimi olduğu söylendi.
- 20 parça seçildi, çünkü önceki dinlemede 10 parça modeller arasındaki küçük bir farkı göstermeye yetmemişti.

**Başarı ölçütü (dinlemeden önce yazıldı, 4 Kasım 2026):**
- **Ana ölçüt:** Her aday (`cfg3_topk0`, `cfg5_topk0`) tabanla aynı 20 parçada eşleştirilmiş Wilcoxon testiyle karşılaştırılır. İki karşılaştırma yapıldığı için Bonferroni düzeltmesi uygulanır (p < 0,025). Bir aday iki koşulu birlikte sağlarsa "kulakla daha iyi" sayılır:
  1. Melodi puanı tabandan anlamlı biçimde yüksek.
  2. Uğultu puanı tabandan anlamlı biçimde yüksek değil. Rastgelelik artışı, uğultu ya da hışırtı olarak duyulabilir.
- **İki aday da sağlarsa:** Melodi puanı yüksek olan seçilir. Eşitse stil doğruluğu yüksek olan (`cfg5_topk0`) seçilir.
- **Hiçbiri sağlamazsa:** Taban ayar kalır.
- **Seçilen ayar:** Sonraki tanıların ve Ç9 eğitiminin değerlendirme ayarı olur.
- **Ek bilgi (karar vermez):**
  - Davul puanları.
  - `cfg3_topk0` ile `cfg5_topk0` arasındaki fark.
  - 60 kesitte `pitch_change ~ melodi` ve `chroma_clarity ~ melodi` ilişkileri: nota değişimi yükselirken melodi puanı da yükseliyor mu?

**Sınırlılıklar:**
- Tek dinleyici var ve bu kişi aynı zamanda yazar.
- Örnekleme ayarı aynı seed ile karşılaştırılıyor ama üretim rastgele. Her ayar her parça için tek bir örnek.

**Çalıştırmak**
```
python src/eval/make_sampling_listening.py --config experiments/ornekleme_dinleme_transformer_style10/config.yaml
python -m http.server 8602 --bind 0.0.0.0 --directory experiments/ornekleme_dinleme_transformer_style10/dinleme/sayfa
python src/eval/review_harmonic_listening.py --config experiments/ornekleme_dinleme_transformer_style10/config.yaml --ratings experiments/ornekleme_dinleme_transformer_style10/dinleme/melodi_zeynep.csv --listener zeynep
```

**Dosyalar**
- `dinleme/sayfa/`: Dinleyiciye açılan tek klasör.
- `dinleme/key.csv`: Cevap anahtarı.
- `olcumler/kesitler.csv` ve `olcumler/ozet.json`: Kesit başına ölçümler.
- `code/`: Çalıştırıldığı andaki kod.

**Sonuç (5 Kasım 2026, dinleyici: zeynep, 60 kesitin hepsi, boş soru yok)**

Puanlar sayfanın tarayıcı kaydından `src/eval/listening_server.py` aracılığıyla `dinleme/melodi_zeynep.csv` dosyasına yazıldı. İlk 10 kesit, dinleyicinin ekran görüntüleriyle karşılaştırıldı ve birebir aynı çıktı.

| Ayar (20 parça) | Melodi | Davul | Uğultu | Melodi = 1 | Melodi ≥ 3 | Uğultu ≥ 4 | Nota değişimi | Ton netliği | Sessiz kare |
|---|---|---|---|---|---|---|---|---|---|
| `cfg3_topk250` (taban) | 1,50 | 4,00 | 4,75 | 13 | 2 | 19 | 0,190 | 0,168 | 0,060 |
| `cfg3_topk0` | 1,75 | 3,85 | 4,65 | 9 | 4 | 18 | 0,229 | 0,161 | 0,006 |
| `cfg5_topk0` | 1,95 | 3,35 | 4,40 | 10 | 5 | 17 | 0,218 | 0,172 | 0,006 |

**Tabanla karşılaştırma** (eşleştirilmiş Wilcoxon, n = 20, Bonferroni sonrası eşik p < 0,025):

| | Melodi | Davul | Uğultu |
|---|---|---|---|
| `cfg3_topk0` − taban | +0,25 (p = 0,096) | −0,15 (p = 0,69) | −0,10 (p = 0,61) |
| `cfg5_topk0` − taban | +0,45 (p = 0,133) | −0,65 (p = 0,18) | −0,35 (p = 0,32) |

- **Ölçüt sağlanmadı.** İki adayın da melodi puanı tabandan anlamlı biçimde yüksek değil. Kurala göre taban ayar (CFG 3, sıcaklık 1, top-k 250) kalıyor.
- **Yön adaylardan yana, ama farklar küçük.** İki aday da melodide biraz daha yüksek, davul ve uğultuda biraz daha düşük. Hiçbiri anlamlı değil.
  - "Top-k kapalı = rastgelelik = daha çok hışırtı" korkusu kulakla doğrulanmadı; uğultu artmadı.
  - Top-k kapatmak ölçümde sessizliği 0,060'tan 0,006'ya indiriyor.
- **Asıl sonuç: örnekleme ayarı sorunu çözmüyor.**
  - 60 kesitin 54'ünde uğultu 4–5, 32'sinde melodi 1.
  - Melodi 3 ve üstü alan 11 kesitin 6'sı classical ya da jazz.
  - Ölçümde nota değişimi gerçek seviyeye yaklaşsa da (0,190 → 0,229) kulak farkı küçük. Ton netliği değişmiyor (0,161–0,172).
  - Sorun örneklemede değil, modelin ürettiği token'larda.
- **Puan ölçeği önceki setten daha sert.** Örneğin `cfg3_topk250` burada melodi 1,50, uğultu 4,75 aldı; önceki sette aynı ayar 1,7 ve 3,7 almıştı. Bu sette gerçek kesit olmadığı için ölçek kaymış olabilir. Ayarlar arası karşılaştırma aynı set içinde yapıldığı için bundan etkilenmiyor.
- **Ölçümler kulağı yine izliyor** (60 üretim kesiti, Spearman):
  - nota değişimi ~ melodi +0,38 (p = 0,003)
  - ton netliği ~ melodi +0,32 (p = 0,012)
  - sessiz kare ~ melodi −0,37 (p = 0,004)
  - harmonik oran ~ davul −0,19 (p = 0,15): bu sette anlamlı değil
  - spektral düzlük ~ uğultu +0,01: uğultuyu yine yakalamıyor

**Karar:** Değerlendirme ayarı CFG 3, sıcaklık 1, top-k 250 olarak kalıyor. Böylece önceki bütün sonuçlarla karşılaştırılabilirlik de korunuyor. Top-k kapalı ayarlar kulağa zarar vermediği ve sessizliği kaldırdığı için ileride yeniden denenebilir. Ama bu dinlemeye dayanarak "daha iyi" denemez.

Ayrıntı: `dinleme/ratings_zeynep.csv` ve `dinleme/ozet_zeynep.json`.
