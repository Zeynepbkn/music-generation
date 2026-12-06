# transformer_style10_dropout02

**Soru:** Ezberlemeye karşı daha güçlü düzenlileştirme (Ç9), mevcut veriyle Transformer'ı iyileştirir mi?

**Neden bu deney:** `transformer_style10`'un sonunda eğitim kaybı 4,08, validation kaybı 5,44 ve 12.000. adımdan sonra validation neredeyse düşmüyor (B8). Bu deney yalnızca `transformer_style10_yari_veri` deneyi "fark küçük" sonucunu verirse çalışır; yani veri darboğaz değilse mevcut veriyle yapılır.

**`transformer_style10`'dan farkı:** Yalnızca `model.dropout: 0.2` (önceden 0,1). Veri, validation seti (mühürlü), öğrenme hızı, adım sayısı, erken durdurma ve seed aynı.

**Ölçümler** (style10 ile aynı validation seti ve aynı 40 prompt):
- En iyi validation kaybı ve eğitim–validation farkı.
- Etiketli üretimde nota değişimi, ton netliği ve sessiz kare: eşleştirilmiş Wilcoxon, `results/transformer_audio_kesit4_style10_vs_dropout02.json`.
- Stil yoklaması, kod kullanımı ve tekrar.

**Başarı ölçütü (eğitimden önce yazıldı, 5 Kasım 2026):**
- En iyi validation kaybı style10'dan (5,381) düşük olmalı.
- Ya da validation kaybı kötüleşmeden eğitim–validation farkı belirgin biçimde azalmalı.
- Etiketli üretimde nota değişimi ve ton netliği style10'dan kötü olmamalı (p ≥ 0,05 ya da daha yüksek).
- Ölçüt sağlanırsa kulakla da doğrulanır: kör dinleme, style10 ile aynı parçalarda.

**Çalıştırma:** `experiments/transformer_style10_yari_veri/zincir.ps1` tarafından, karar "fark küçük" çıkarsa kendiliğinden başlatılır. Elle başlatmak için:
`python src/train/train_transformer.py --config experiments/transformer_style10_dropout02/config.yaml`

**Sonuç:** Başlatılmadı. Yarım veri deneyi "veri önemli" kararını verdi (validation kaybı +0,63 nat). Ç9 önce veri büyütülüp ardından büyük veride çalıştırılacak; config hazır duruyor.
