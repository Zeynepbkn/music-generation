# Ön kayıt: Adım 1, kısa VQ-VAE denemeleri

**Yazıldığı an:** 16 Kasım 2026, Adım 0 ölçüldükten sonra, kısa eğitimler başlamadan önce.

**Kanıt:** Bu dosyanın SHA-256 özeti üç eğitimin `train.log` dosyasına yazılır.

**Plan:** `docs/sifirdan_egitim_plani.md`.

## Adım 0 sonucu (taban, eğitim yok)

Mevcut VQ-VAE'de çözücüye yalnızca ilk k seviye verildiğinde, 299 validation parçasında:

| Verilen seviyeler | `vqvae_rvq4_x4_main` L1 (dB) | melodi (kroma korelasyonu) | `vqvae_rvq4_x4_short` L1 (dB) | melodi |
|---|---|---|---|---|
| 0 | 4,84 | 0,579 | 4,96 | 0,484 |
| 0–1 | 3,79 | 0,746 | 4,19 | 0,643 |
| 0–2 | 3,26 | 0,805 | 3,90 | 0,693 |
| 0–3 | 3,00 | 0,832 | 3,79 | 0,713 |

Kaynak: `experiments/vqvae_rvq4_x4_main/diagnostics/seviye_merdiveni.json`, `experiments/vqvae_rvq4_x4_short/diagnostics/seviye_merdiveni.json`.

Bu ölçüm kör dinlemedeki merdivenle aynı sırayı veriyor (1. seviye en büyük katkı, sonra 2., 3. seviye küçük). Bu yüzden kısa denemelerde dinleme yerine bu ölçüm kullanılır. Kulakla doğrulama Adım 3'te yapılır.

## Denemeler

Üçü de 8.000 adım, aynı train seti (2.635 parça), aynı seed; ayarlar `vqvae_rvq4_x4_short` ile aynı.

| Deney | Değişiklik |
|---|---|
| `vqvae_kisa_taban_veri2635` (T) | Yok. Eski kısa deneme 2.310 parçayla eğitilmişti; karşılaştırma aynı veriyle olsun diye yeniden eğitilir. |
| `vqvae_kisa_seviye_birakma` (D1) | Seviye bırakma: 0,5 olasılıkla yalnızca ilk k seviye, k 1–4 arasında rastgele |
| `vqvae_kisa_seviye_birakma_kroma` (D1+D2) | D1 ve 0. seviyeden kroma tahmini kaybı (ağırlık 1,0) |

Ölçüm: `python src/eval/vqvae_level_ladder.py --checkpoint experiments/<deney>/checkpoints/best.pt`.

## Karar kuralı

Bütün karşılaştırmalar T'ye göre.

**Kalite koşulu (ikisi de):**
- Bütün seviyelerle L1, T'den en fazla 0,30 dB kötü.
- Bütün seviyelerle melodi, T'den en fazla 0,03 düşük.

**Toplama koşulu:**

| Sonuç | Anlamı |
|---|---|
| Adayın yalnız 0. seviyeyle melodisi ≥ T'nin 0–1. seviyeyle melodisi | **Güçlü:** tek seviye, eskiden iki seviyenin taşıdığını taşıyor |
| Değil, ama adayın 0–1. seviyeyle melodisi ≥ T'nin 0–2. seviyeyle melodisi | **Kısmi:** iki seviye, eskiden üç seviyenin taşıdığını taşıyor |
| İkisi de değil | **Başarısız** |

**Seçim:**
- Kalite koşulunu sağlamayan aday elenir.
- Kalan adaylardan daha yüksek basamaktaki (güçlü > kısmi) seçilir.
- İkisi aynı basamaktaysa D1 seçilir (daha basit); D1+D2 ancak yalnız 0. seviyeyle melodisi D1'den en az 0,05 yüksekse seçilir.
- Hiçbir aday geçemezse tam VQ-VAE eğitimi başlatılmaz; sonuç raporlanır ve tasarım yeniden ele alınır.

## Bu ölçümün söylemediği

- D2'de ölçüm ile eğitim hedefi akraba (ikisi de kroma). D1+D2'nin sayısı bu yüzden biraz iyimser olabilir; asıl sınama Adım 3'teki dinlemedir.
- Seviyelerin ne kadar kolay tahmin edildiği burada ölçülmez. Bilgi için her deneyin kod kullanımı ve perplexity değeri raporlanır, karar için kullanılmaz.
