# Ön kayıt: Adım 1b, yalnız 0. seviyeyi gören kısa renderer denemeleri

**Yazıldığı an:** 16 Kasım 2026, token'lar çıkarılmadan ve renderer eğitimleri başlamadan önce. Özeti üç eğitimin `train.log` dosyasında ve `kulak_kontrolu/uretim.log` dosyasının ilk satırında.

## Soru

Adım 1'in kulak kontrolünde "seviye bırakma + kroma" ayarı geçemedi (`../sifirdan_adim1_kisa_vqvae_denemeleri/README.md`): yalnız 0. seviyeyle taban 1,11, aday 1,22. İki açıklama ayrılamadı:

1. Melodi bilgisi 0. seviyede yok.
2. Bilgi var, ama L1 ile eğitilmiş VQ-VAE çözücüsü onu duyulur hâle getiremiyor (belirsiz yerde ortalamaya kaçıp bulanık ses veriyor).

Bu deneme ikinciyi sınar: çözücü yerine, yalnız 0. seviyeyi görerek eğitilmiş üretici bir renderer (flow matching) kullanılır.

## Eğitimler

Üçü de 10.000 adım, 2.635 parçalık train seti, aynı seed; diğer ayarlar `renderer_flow_main` ile aynı.

| Deney | VQ-VAE | Renderer'a verilen seviyeler |
|---|---|---|
| `renderer_kisa_taban_4seviye` (T4) | `vqvae_kisa_taban_veri2635` | 0–3 |
| `renderer_kisa_taban_0seviye` (T0) | `vqvae_kisa_taban_veri2635` | 0 |
| `renderer_kisa_aday_0seviye` (A0) | `vqvae_kisa_seviye_birakma_kroma` | 0 |

T4, kısa eğitimli bir renderer'ın bütün bilgiyle ne kadar iyi olabildiğini gösteren referanstır.

## Kulak kontrolü

- 20 validation parçası (stil başına 2), `random.Random(4)`, track_id'ye göre sıralı listeden; önceki dört dinleme testinin parçaları ve 4 eğitim örneği hariç.
- Her parçanın ortasından 20 sn. Dört hâl: gercek (gerçek mel), T4, T0, A0. Renderer çıktıları seed 0 ile, hepsi Vocos'la sese çevrilir.
- 20 grup, harfler rastgele, 1–5 melodi puanı. Analiz: eşleştirilmiş Wilcoxon (iki yönlü).

## Karar kuralı

"Anlamlı" = fark en az 0,5 puan ve p < 0,05.

**Geçerlilik:** T4 − T0 anlamlı olmalı. Değilse bu kurulum bilgi miktarını ayırt edemiyor demektir; sonuç "kararsız" yazılır.

| Sonuç | Karar |
|---|---|
| A0 − T0 anlamlı (A0 yüksek) | 0. seviyedeki melodi bilgisi üretici bir renderer'la duyuluyor. Plan seçilen ayarla Adım 2'den devam eder. |
| Diğer | Tek seviyede melodi toplama fikri bu tasarımla kapanır. Tam eğitim başlatılmaz. |

Ayrıca raporlanır, karara girmez: A0 − T4.

## Sınırlar

- Renderer'lar kısa eğitimli (tam eğitim 100.000 adım). Mutlak puanlar düşük çıkabilir; karar farklara bakar.
- A0 ile T0 arasındaki fark hem kroma hedefinden hem seviye bırakmadan gelebilir; bu test ikisini ayırmaz.
