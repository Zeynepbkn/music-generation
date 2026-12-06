# Deney: Transformer boyut taraması (Optuna)

**Durum:** Kuruldu, 18 Kasım 2026. Ton kaydırma eğitimleri bitince kendiliğinden başlayacak.

## Soru

Bugünkü Transformer'ın boyutu (genişlik 512, 12 katman, 43 M parametre, dropout 0,1, öğrenme hızı 3e-4) hiç sorgulanmadı. Bu veri miktarı için daha iyi bir boyut var mı?

## Dayanak

- Veri yaklaşık 63 M token (202,6 saat × ~21,5 kare/sn × 4 seviye). Parametre başına ~1,5 token düşüyor; dil modellerinde iyi kabul edilen oran ~20.
- `transformer_style10_yari_veri`: veri yarıya inince kayıp 0,63 nat kötüleşti. Model büyük ihtimalle veriyle sınırlı.
- Beklenti: daha büyük model kazandırmaz, daha küçük model ya da daha yüksek dropout aynı ya da daha iyi sonuç verebilir. Bu bir tahmin; tarama bunu ölçüyor.

## Yöntem

- **Araç:** `src/train/optuna_transformer.py`. Her deneme değiştirilmemiş eğitim kodunun (`train_transformer.py`) kısa bir çalıştırması.
- **Arama alanı:**

| Ayar | Değerler |
|---|---|
| Genişlik (`dim`, kafa sayısı = dim / 64) | 384, 512, 640, 768 |
| Katman (`layers`) | 6, 8, 12, 16 |
| Dropout | 0,0, 0,1, 0,2, 0,3 |
| Öğrenme hızı | 1e-4, 2e-4, 3e-4, 5e-4 |

  Parametre aralığı 15 M (384 × 6) ile 122 M (768 × 16) arası.
- **Her deneme:** 15.000 adım (öğrenme hızı programı bu uzunluğa göre), her 1.000 adımda validation kaybı. Dinleme örneği üretilmez.
- **İlk deneme bugünkü model:** referans olarak hep o çalışır.
- **Örnekleyici:** TPE (seed 0, ilk 6 deneme rastgele).
- **Erken kesme:** MedianPruner. İlk 5 deneme tam çalışır. Sonrakiler 5.000. adımdan itibaren, aynı adımdaki önceki denemelerin ortancasından kötüyse kesilir.
- **Hedef:** Denemenin en düşük validation kaybı (yalnızca validation; test kullanılmaz). 0. seviye kaybı da kaydedilir, çünkü melodi o seviyede.
- **Veri ayarı:** `--base-config auto`. İki ton kaydırma eğitimi bitince ön kayıttaki A ölçütüne bakılır: aday en az 0,02 nat daha iyiyse kopyalı ayar, değilse kopyasız ayar kullanılır. Seçim `veri_secimi.txt` dosyasına yazılır.

## Çıktılar

- `optuna.db`: Optuna çalışması. Aynı komutla kaldığı yerden devam eder.
- `ozet.csv`: her denemenin ayarları, parametre sayısı, en iyi kayıp, 0. seviye kaybı, süre, kesildi mi.
- `denemeler/deneme_XXX/`: her denemenin `train.log`, `curves/`, `config_resolved.yaml` dosyaları. Disk için checkpoint'ler silinir.

## Sınırlar

- Kısa denemedeki sıralama tam eğitimde değişebilir. Bu yüzden tarama yalnızca aday seçer: en iyi 2 aday tam eğitilip kör dinlemeyle karşılaştırılır. Bunun karar kuralı tam eğitimlerden önce ayrıca yazılacak.
- Büyük modeller başta yavaş öğrenir ve erken kesilebilir. 5.000 adımlık bekleme bunu azaltır, ama tamamen ortadan kaldırmaz.
- Süre: 20 deneme, kesmelerle birlikte tahminen 15–20 saat.

## Çalıştırma

```
python src/train/optuna_transformer.py --base-config auto --n-trials 20
```
