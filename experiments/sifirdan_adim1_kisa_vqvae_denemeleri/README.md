# Sıfırdan eğitim planı, Adım 0–1: melodiyi az seviyede toplayan VQ-VAE (kısa denemeler)

**Durum:** Bitti (16 Kasım 2026). Ölçümde seçilen ayar (seviye bırakma + kroma) kulak kontrolünü geçemedi; tam eğitim başlatılmadı.

**Plan:** `docs/sifirdan_egitim_plani.md`. **Karar kuralı:** `on_kayit_karar_kurali.md` (sha256 `75bbf432…f33e39`, üç eğitimin `train.log` dosyasında).

## Soru

VQ-VAE, melodiyi daha az RVQ seviyesinde taşıyacak şekilde eğitilebilir mi? Dayanak: kör dinlemede melodiyi 0, 1 ve 2. seviyeler birlikte taşıyordu (`../seviye_merdiveni_testi_transformer_style10/`).

## Denemeler

Üçü de 8.000 adım, 2.635 parçalık train seti, aynı seed. Deney klasörleri: `../vqvae_kisa_taban_veri2635/`, `../vqvae_kisa_seviye_birakma/`, `../vqvae_kisa_seviye_birakma_kroma/`. Çalıştırma: `calistir.ps1`.

## Sonuç

Melodi ölçümü (gerçek mel ile kroma korelasyonu), çözücüye yalnızca ilk k seviye verildiğinde, 299 validation parçası. Kaynak: her deneyin `diagnostics/seviye_merdiveni.json` dosyası.

| Verilen seviyeler | Taban | Seviye bırakma | Seviye bırakma + kroma |
|---|---|---|---|
| 0 | 0,483 | 0,494 | **0,714** |
| 0–1 | 0,639 | 0,612 | 0,779 |
| 0–2 | 0,688 | 0,645 | 0,796 |
| 0–3 | 0,704 | 0,657 | 0,802 |

L1 (dB), aynı düzen:

| Verilen seviyeler | Taban | Seviye bırakma | Seviye bırakma + kroma |
|---|---|---|---|
| 0 | 4,99 | 4,89 | 4,99 |
| 0–1 | 4,23 | 4,28 | 4,27 |
| 0–2 | 3,93 | 4,10 | 3,99 |
| 0–3 | 3,82 | 4,05 | 3,89 |

## Karar (ön kayıtlı kurala göre)

| Aday | Kalite koşulu | Toplama koşulu | Sonuç |
|---|---|---|---|
| Seviye bırakma | Sağlanmadı: bütün seviyelerle melodi 0,047 düştü (sınır 0,03) | Sağlanmadı: 0,494 < 0,639 ve 0,612 < 0,688 | Elendi |
| Seviye bırakma + kroma | Sağlandı: L1 +0,07 dB (sınır 0,30), melodi +0,098 | **Güçlü:** yalnız 0. seviyeyle 0,714 ≥ tabanın 0–1. seviyeyle 0,639 | **Seçildi** |

- Seçilen ayarda tek seviye, tabanın dört seviyesinin tamamından (0,704) fazla melodi ölçümü veriyor.
- Seviye bırakma tek başına işe yaramadı; fark kroma hedefinden geliyor.

## Kulak kontrolü (16 Kasım 2026): ölçüm doğrulanmadı

Ön kayıt: `kulak_kontrolu/on_kayit_karar_kurali.md`. Sonuç: `kulak_kontrolu/dinleme/sonuc.json`. 10 gruptan 9'u tam puanlandı (`grup06_Y` boş); eksik grup kararı değiştiremez.

| Hâl | Melodi puanı (1–5) | Melodi ölçümü (299 parça) |
|---|---|---|
| gercek | 4,44 | — |
| taban_tum (4 seviye) | 2,00 | 0,704 |
| taban_0 (yalnız 0. seviye) | 1,11 | 0,483 |
| aday_0 (yalnız 0. seviye) | 1,22 | 0,714 |

- aday_0 − taban_0 = +0,11 (2 yüksek, 6 eşit, 1 düşük; p = 1,0). Kural: **doğrulanmadı, tam eğitim başlatılmaz.**
- aday_0, ölçümde taban_tum'a eşitti (0,714 / 0,704) ama kulakta 0,78 puan altında (p = 0,03).
- Sonuç: kroma hedefiyle eğitilmiş bir modelde kroma korelasyonu melodi ölçümü olarak geçersiz. Model nota istatistiğini tutturuyor, duyulan melodiyi üretmiyor.

Yorumu sınırlayan iki şey:
- Kroma başlığı, 0. seviyeden kromayı çok iyi tahmin ediyor (kayıp 0,039). Yani nota bilgisi 0. seviyede var; duyulmamasının nedeni bilginin eksikliği de olabilir, L1 ile eğitilmiş çözücünün belirsiz yerde ortalamaya kaçıp bulanık ses vermesi de.
- Bu yolda (kısa eğitim, renderer yok) tabanın dört seviyesi bile 2,00 alıyor; testin ayırt etme aralığı dar.

## Sınırlar

- Ölçüm ile kroma hedefi akraba. Sayı iyimser olabilir; kulakla doğrulama gerekiyor.
- Kroma hedefinin seviye bırakma olmadan tek başına etkisi denenmedi.
- 0. seviyenin ne kadar kolay tahmin edildiği ölçülmedi. Üç denemede de kod kullanımı %100, perplexity ~1.000.
