# Ön kayıt: Adım 1 kulak kontrolü

**Yazıldığı an:** 16 Kasım 2026, kesitler üretilmeden önce. Özeti `uretim.log` dosyasının ilk satırında.

## Soru

Kısa denemede "seviye bırakma + kroma" ayarı, melodi ölçümünde 0. seviyeyi tek başına 0,483'ten 0,714'e çıkardı (`../README.md`). Ölçüm ile eğitim hedefi akraba. Bu fark kulakta da var mı?

## Kesitler

- 10 validation parçası (stil başına 1), `random.Random(3)`, track_id'ye göre sıralı listeden; önceki üç dinleme testinin parçaları ve 4 eğitim örneği hariç.
- Her parçanın ortasından 20 sn mel. Dört hâl, hepsi Vocos'la sese çevrilir (renderer yok):

| Kod | Hâl |
|---|---|
| gercek | Gerçek mel |
| taban_tum | `vqvae_kisa_taban_veri2635`, 4 seviyenin hepsi |
| taban_0 | `vqvae_kisa_taban_veri2635`, yalnız 0. seviye |
| aday_0 | `vqvae_kisa_seviye_birakma_kroma`, yalnız 0. seviye |

## Dinleme ve karar

- 10 grup, dört hâl harflerle rastgele sırada, 1–5 melodi puanı. Sesler bulanık olacak; yalnızca melodinin takip edilebilirliği puanlanır.
- Analiz: eşleştirilmiş Wilcoxon (iki yönlü).

| Sonuç | Karar |
|---|---|
| aday_0 − taban_0 ≥ +0,5 ve p < 0,05 | Ölçüm kulakla doğrulandı. Tam VQ-VAE eğitimi (Adım 2) başlatılır. |
| Diğer | Doğrulanmadı. Tam eğitim başlatılmaz; tasarım yeniden ele alınır. |

Ayrıca raporlanır, karara girmez: aday_0 − taban_tum (tek seviye, tabanın dört seviyesine ne kadar yakın).

## Sınır

taban_0'da çözücü hiç yalnız 0. seviyeyle eğitilmedi; aday_0'da eğitildi. Fark hem kroma hedefinden hem seviye bırakmadan gelebilir. Bu test ikisini ayırmaz; yalnızca seçilen ayarın kulakta işe yarayıp yaramadığını söyler.
