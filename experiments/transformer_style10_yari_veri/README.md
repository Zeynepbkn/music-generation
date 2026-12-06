# transformer_style10_yari_veri

**Soru:** Daha fazla eğitim verisi Transformer'ı iyileştirir mi? Yeni veri toplamadan önce öğrenme eğrisiyle tahmin ediliyor: veri yarıya indirilince model ne kadar kötüleşiyor?

**Neden bu deney:** `transformer_style10`'da validation kaybı 12.000. adımdan sonra 5,38–5,46 arasında kaldı; eğitim kaybı ise 5,04'ten 4,08'e indi. Model 2.310 parçayı ezberliyor. Veri darboğazsa yarım veride kayıp belirgin biçimde kötüleşmeli ve 2 kat veride belirgin biçimde iyileşmeli. Fark küçükse darboğaz veri değildir; o zaman yeni veri toplamak yerine mevcut veriyle Ç9'a (ezberlemeye karşı düzenlileştirme) geçilir.

**`transformer_style10`'dan farkı:** Yalnızca `data.train_fraction: 0.5`.
- Her stilin eğitim parçalarının yarısı seed 0 ile seçildi: 1.153 parça, 77,6 saat, 355 sanatçı. Tam veri 2.310 parça, 157,6 saat, 488 sanatçı.
- Stil payları tam veriden en fazla 0,06 puan farklı.
- Seçilen parçalar `train_tracks.csv` dosyasında.
- Validation seti aynı (mühürlü, `data/manifests/sealed/`).
- Model, öğrenme hızı, adım sayısı, erken durdurma ve seed aynı.

**Karar ölçütü (eğitimden önce yazıldı, 5 Kasım 2026):** `src/eval/learning_curve_decision.py`, tam veri = `transformer_style10`. Aşağıdakilerden biri olursa "veri önemli" sayılır:
1. En iyi validation kaybı, tam veriye göre en az **0,03 nat** kötü. Bu, `transformer_main` → `transformer_style10` farkı (0,039) mertebesinde; ses ölçümlerinde görülebilen bir farka eşlik etmişti.
2. Etiketli üretimde, aynı 40 prompt'ta, nota değişimi ya da ton netliği en az **0,02** düşük ve eşleştirilmiş Wilcoxon p < 0,05.

Ayar CFG 3, sıcaklık 1, top-k 250; Ç7'den sonra değişmeyen değerlendirme ayarı.

**Sonuca göre:**
- **Veri önemli:** Ç9 başlatılmaz. Yeni veri, mühür kurallarına uyularak eklenir: yalnızca train'e, stillere orantılı, validation/test sanatçıları hariç. Ç9 sonra büyük veride yapılır.
- **Fark küçük:** Ç9 (`transformer_style10_dropout02`) mevcut veriyle kendiliğinden başlar.

**Çalıştırma:** Bütün zincir `zincir.ps1` ile, kullanıcıdan bağımsız çalışıyor. İlerleme `zincir.log` dosyasında:
1. Yarım veriyle eğitim.
2. 40 prompt'luk tanı (`diagnostics/kesit4/`).
3. style10 ile ses karşılaştırması (`results/transformer_audio_kesit4_style10_vs_yari_veri.json`).
4. Karar (`karar.json`).
5. Fark küçükse Ç9 eğitimi ve tanısı.

**Eklenebilecek veri (5 Kasım 2026'da sayıldı):** MTG-Jamendo etiket tablosu (`data/raw/mtg_jamendo_meta/raw_30s_cleantags_50artists.tsv`, 55.609 parça) ilk seçimin kurallarıyla tarandı. Kurallar: tek stil, en az 60 sn, vokal ve dışlanan etiket yok, sanatçı başına en fazla 12 parça. Manifest'teki ve mühürlü sanatçılara ait parçalar çıkarıldı.
- **Sakin etiketli aday:** yalnızca 92 parça (hepsi ambient). Diğer stillerde kalmadı. Mevcut kurallarla Jamendo tükenmiş durumda.
- **Nötr aday** (sakin etiketi yok, dışlanan etiket de yok): yaklaşık 9.150 parça, yaklaşık 660 saat. Dağılım: electronic 3.377, ambient 1.421, easylistening 1.259, classical 1.094, soundtrack 1.033, jazz 482, chillout 384, newage 101. İlk seçimde bu tür 966 parça `not_calm_tagged` gerekçesiyle dışlanmıştı. Bunlar kullanılacaksa kapsam kararı ve dinleme elemesi gerekir.
- **Lofi ve "other" Jamendo'dan büyütülemiyor.** Mühürdeki stil kuralı (±2 puan) yüzünden, yeni lofi toplanmazsa eğitime en fazla yaklaşık 1.280 parça (+%55) eklenebilir. Lofi payı 5,8'den 3,7 puanın altına inemez.

**Sonuç (5 Kasım 2026): veri önemli.** Karar `karar.json` dosyasında, zincirin çıktısı `zincir.log` dosyasında.

| | Tam veri (`transformer_style10`) | Yarım veri |
|---|---|---|
| En iyi validation kaybı | 5,381 (44.000. adım) | **6,008** (18.000. adım) |
| Erken durma | 60.000 | 34.000 |
| Son eğitim kaybı | 4,08 | 3,87 |
| Etiketli: nota değişimi | 0,195 | 0,202 (p = 0,69) |
| Etiketli: ton netliği | 0,172 | 0,203 (p = 0,11) |
| Etiketli: sessiz kare | 0,059 | 0,083 (p = 0,29) |
| Etiketsiz: sessiz kare | 0,039 | 0,088 (p = 0,032, düzeltmesiz) |

- **1. ölçüt sağlandı, hem de çok aşıldı.** Validation kaybı yarım veride 0,63 nat kötü; eşik 0,03 nat. Yarım veri modeli daha erken en iyi noktasına ulaştı ve daha hızlı ezberledi: eğitim kaybı daha düşük, validation kaybı daha yüksek.
- **2. ölçüt sağlanmadı.** Ses ölçümleri yarım veride kötüleşmedi; nota değişimi ve ton netliği farkları anlamlı değil ve yön yarım veri lehine. Kayıptaki büyük fark bu ölçümlerde görünmüyor. Bu, §4.7'deki bulguyla uyumlu: kayıptaki farklar ses ölçümlerine zayıf yansıyor. Bu ölçümler bu düzeyde ayırt edici olmayabilir.
- **Yorum:** Veri darboğaz. Ancak kayıp genellikle verinin kuvvet yasasıyla düşer; yarıya indirmenin verdiği zarar (0,63), 2 katına çıkarmanın getireceği kazançtan büyük olabilir. Kesin tahmin için üçüncü bir nokta (ör. %75 veri) gerekir.
- **Ç9 başlatılmadı.** Ön kayıt kuralına göre önce veri büyütülecek; Ç9 büyük veride yapılacak.

Karşılaştırma dosyası: `results/transformer_audio_kesit4_style10_vs_yari_veri.json`.
