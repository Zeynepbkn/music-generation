# Seviye merdiveni testi: melodi hangi ince seviyede kayboluyor? (eğitim yok)

**Durum:** Bitti (16 Kasım 2026). Melodiyi 0, 1 ve 2. seviyeler birlikte taşıyor; 3. seviye taşımıyor.

## Soru

0. seviye gerçekken melodi puanı 3,58'den 2,45'e düşüyor. Bu kayıp hangi ince seviyenin üretilmesinden geliyor, ve üretilen ince seviyeler hiç eklenmese daha mı az olurdu?

## Neye dayanıyor?

| Gözlem | Kaynak |
|---|---|
| 0. seviye gerçek, 1–3 üretilmiş: melodi 2,45 (gerçek 3,58) | `../asama2_nedensel_ince_seviye_modeli/dinleme/sonuc.json` |
| İnce seviyeleri daha iyi tahmin eden model kulakta fark yaratmadı (−0,05, p = 0,83) | aynı dosya |
| İnce seviyelerin validation kaybı 5,0–5,7 nat (en kötü 6,93), doğruluk %7: neredeyse rastgele örnekleniyorlar | `../asama2_nedensel_ince_seviye_modeli/train.log` |
| Güncel sistemlerde (ör. MusicLM) token modeli yalnızca kaba/anlamsal token'ları üretir, ince ayrıntıyı ayrı bir çözücü üretir | Literatür; bu projede ölçülmedi, test bunu sınıyor |

## Kurulum

Ön kayıt: `on_kayit_karar_kurali.md` (sha256 `2c45dd94…afef1d`, `uretim.log`'un ilk satırında).

- 20 validation parçası (stil başına 2, seed 2), önceki iki testin parçaları ve 4 eğitim örneği hariç (83 parça dışarıda).
- Her parçanın ortasından 30 sn, beş hâl:

| Kod | Gerçek seviyeler | Üretilen |
|---|---|---|
| G | 0–3 | — |
| C | 0–2 | 3 |
| B | 0–1 | 2–3 |
| A | 0 | 1–3 |
| E | 0 | hiçbiri (renderer'a yalnızca 0. seviye) |

- Üreten model: `transformer_style10` best (44.000. adım), CFG 3, sıcaklık 1, top-k 250.

## Çalıştırma

```
python src/eval/level_ladder_test.py
python src/eval/listening_server.py --page experiments/seviye_merdiveni_testi_transformer_style10/dinleme/sayfa --out experiments/seviye_merdiveni_testi_transformer_style10/dinleme/puanlar.csv --port 8615
python src/eval/level_ladder_test.py --analyse
```

## Dosyalar

| Dosya / klasör | İçerik |
|---|---|
| `on_kayit_karar_kurali.md` | Ön kayıt: kesitler, analiz, karar tabloları |
| `uretim.log`, `konsol_cikti.txt` | Üretim kaydı (ilk satır ön kaydın özeti) |
| `kesitler/<stil>_<no>_{G,C,B,A,E}.wav` | 100 kesit |
| `olcumler/kesitler.csv`, `olcumler/ozet.json` | Destek ölçümleri (karar için kullanılmaz) |
| `dinleme/sayfa/`, `dinleme/cevap_anahtari.json`, `dinleme/puanlar.csv`, `dinleme/sonuc.json` | Kör dinleme ve ön kayıtlı analiz |

## Sonuç

Kör dinleme: 20 grup, tek dinleyici, 1–5 melodi puanı (`dinleme/sonuc.json`).

| Hâl | Gerçek seviyeler | Melodi puanı | Nota değişimi | Ton netliği |
|---|---|---|---|---|
| G | 0–3 | 3,35 | 0,235 | 0,195 |
| C | 0–2 | 3,60 | 0,235 | 0,191 |
| B | 0–1 | 3,10 | 0,232 | 0,182 |
| A | 0 | 2,15 | 0,216 | 0,163 |
| E | 0 (ince seviye verilmedi) | 1,45 | 0,172 | 0,106 |

| Karşılaştırma | Fark | Yüksek / eşit / düşük | p | Anlamlı (≥ 0,5 ve p < 0,05) |
|---|---|---|---|---|
| Geçerlilik: G − A | +1,20 | 14 / 5 / 1 | 0,003 | evet |
| A → B (1. seviye gerçek oldu) | +0,95 | 12 / 7 / 1 | 0,003 | evet |
| B → C (2. seviye gerçek oldu) | +0,50 | 8 / 12 / 0 | 0,008 | evet |
| C → G (3. seviye gerçek oldu) | −0,25 | 1 / 15 / 4 | 0,16 | hayır |
| E − A | −0,70 | 2 / 7 / 11 | 0,008 | evet |

## Karar (ön kayıtlı kurala göre)

- **Karar 1:** Kayıp 1. ve 2. seviyelerde. 3. seviyenin üretilmesi melodiye zarar vermiyor.
- **Karar 2:** Bu renderer ince seviyeler olmadan çalışamıyor. Ön kayıttaki sınır gereği bu, "ince seviyeler gerekli" kanıtı sayılmaz; renderer yeniden eğitilmeden hüküm verilemez.

## Ne anlama geliyor?

- Melodi yalnızca 0. seviyede değil: 0, 1 ve 2. seviyeler birlikte taşıyor. "İnce ayrıntıyı tamamen renderer'a bırak" fikri 1–2. seviyeler için desteklenmedi; onlar duyulan melodi bilgisini taşıyor.
- Token olarak üretilmesi gerekmeyen tek seviye 3. seviye.
- Asıl sorun: Transformer'ın üç seviyeyi (her biri 1.024 kod) doğru tahmin etmesi gerekiyor, 1–2. seviyelerde kaybı 5,0–5,4 nat. Bu, temsilin (VQ-VAE) melodiyi çok seviyeye yaymasıyla ve veri miktarıyla ilgili.
- Nota değişimi ve ton netliği bu testte puan sırasını izledi (G ≈ C > B > A > E).
- Denenmemiş ucuz seçenek: 1–3. seviyeleri düşük sıcaklıkla örneklemek.
