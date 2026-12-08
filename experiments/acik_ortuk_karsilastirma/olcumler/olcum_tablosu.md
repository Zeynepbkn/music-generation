# Test seti ölçüm tablosu (yalnızca raporlanır, karara girmez)

Referans: test setinin 297 parçasının orta 20 sn'si (gercek). gercek satırı: referansın A ve B yarıları birbirine karşı (taban).

| Kaynak | FAD-VGGish ↓ | FAD-CLAP ↓ | KAD ↓ | CLAP stil ↑ | Stil doğruluk ↑ | KL-PaSST ↓ | PQ ↑ | PC | CE ↑ | CU ↑ | E1 | Kesit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gercek | 0.679 | 0.100 | 0.5 | 0.300 | 0.25 | 0.55 | 7.75 | 5.44 | 7.27 | 7.67 | 9 | 297 |
| vae_tavan | 0.620 | 0.127 | -0.6 | 0.285 | 0.20 | 0.46 | 7.81 | 5.50 | 7.37 | 7.73 | 8 | 297 |
| seslestirici | 2.274 | 0.394 | 18.9 | 0.267 | 0.20 | 0.50 | 7.79 | 5.57 | 7.16 | 7.69 | 1 | 297 |
| zincir | 2.853 | 0.464 | 16.5 | 0.298 | 0.34 | 0.52 | 7.37 | 5.77 | 6.85 | 7.28 | 2 | 297 |
| v2b | 1.336 | 0.255 | 3.8 | 0.342 | 0.45 | 0.42 | 7.57 | 5.48 | 7.25 | 7.55 | 9 | 297 |
| v2 | 1.344 | 0.256 | 8.0 | 0.347 | 0.47 | 0.43 | 7.50 | 5.46 | 7.18 | 7.51 | 13 | 297 |
| sifirdan | 3.746 | 0.642 | 96.6 | 0.239 | 0.29 | 0.82 | 6.90 | 4.57 | 5.94 | 7.06 | 55 | 297 |

## Nota takibi (Basic Pitch; çıktı, girdi rulosuna karşı; 25 kare/sn, kesilen 20 sn)

| Kaynak | Nota F1 (başlangıç, 50 ms) ↑ | Kare F1 ↑ | Kroma melodi doğruluğu ↑ | Kroma korelasyonu ↑ | Kesit |
|---|---|---|---|---|---|
| gercek | 0.900 | 0.952 | 0.971 | 0.993 | 297 |
| vae_tavan | 0.507 | 0.745 | 0.855 | 0.951 | 297 |
| seslestirici | 0.510 | 0.742 | 0.837 | 0.944 | 297 |
| zincir | 0.466 | 0.707 | 0.826 | 0.935 | 297 |

## Sembolik melodi istatistikleri: gerçeğe örtüşme alanı (OA, Yang ve Lerch 2020) ↑

| Kaynak | nota_sayisi | perde_sayisi | perde_araligi | perde_araligi_ort | ioi_ort | cok_seslilik | perde_sinifi_entropisi | ortalama |
|---|---|---|---|---|---|---|---|---|
| gercek | 0.926 | 0.933 | 0.937 | 0.937 | 0.841 | 0.940 | 0.906 | 0.917 |
| vae_tavan | 0.675 | 0.768 | 0.855 | 0.876 | 0.680 | 0.761 | 0.923 | 0.791 |
| seslestirici | 0.648 | 0.633 | 0.607 | 0.789 | 0.609 | 0.828 | 0.841 | 0.708 |
| zincir | 0.625 | 0.611 | 0.624 | 0.777 | 0.613 | 0.792 | 0.773 | 0.688 |
| v2b | 0.674 | 0.740 | 0.849 | 0.845 | 0.688 | 0.709 | 0.895 | 0.771 |
| v2 | 0.592 | 0.738 | 0.848 | 0.812 | 0.654 | 0.646 | 0.886 | 0.739 |
| sifirdan | 0.762 | 0.870 | 0.758 | 0.715 | 0.458 | 0.801 | 0.901 | 0.752 |
