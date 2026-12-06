# Ölçüm tablosu (karara girmez)

referans satırı: referansın iki yarısı birbirine karşı (taban). gercek: 99 ölçüm parçasının aslı; seslestirici: aynı parçaların gerçek notalarıyla (zincirin üst sınırı); zincir: besteci → sesleştirici, aynı stil ve tohumlarla.

| Kaynak | FAD-CLAP ↓ | KAD ↓ | CLAP stil ↑ | Stil doğruluk ↑ | KL-PaSST ↓ | PQ ↑ | PC | CE ↑ | CU ↑ | E1 | Kesit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| referans | 0.154 | 2.2 | 0.337 | 0.36 | 0.50 | 7.83 | 5.42 | 7.39 | 7.81 | 2 | 180 |
| gercek | 0.143 | 6.8 | 0.279 | 0.19 | 0.46 | 7.71 | 5.60 | 7.27 | 7.68 | 2 | 99 |
| seslestirici | 0.389 | 26.1 | 0.251 | 0.15 | 0.40 | 7.87 | 5.64 | 7.22 | 7.75 | 0 | 99 |
| zincir | 0.538 | 90.1 | 0.272 | 0.19 | 0.44 | 7.38 | 5.51 | 6.56 | 7.30 | 8 | 99 |
| hibrit_v2 | 0.331 | 25.9 | 0.299 | 0.33 | 0.39 | 7.50 | 5.57 | 7.22 | 7.44 | 7 | 100 |
| sifirdan | 0.724 | 161.3 | 0.242 | 0.27 | 0.58 | 6.88 | 4.75 | 6.12 | 7.03 | 16 | 100 |

## Melodi ölçüleri (Basic Pitch); parantezde referansa mutlak uzaklık

| Kaynak | nota_orani | baslangic_hizi | perde_entropisi | ton_netligi |
|---|---|---|---|---|
| referans | 0.896 (0.000) | 14.112 (0.000) | 2.584 (0.000) | 0.800 (0.000) |
| gercek | 0.900 (0.004) | 14.402 (0.289) | 2.402 (0.182) | 0.813 (0.013) |
| seslestirici | 0.943 (0.047) | 15.569 (1.456) | 2.574 (0.010) | 0.823 (0.023) |
| zincir | 0.855 (0.041) | 8.622 (5.490) | 2.525 (0.059) | 0.717 (0.084) |
| hibrit_v2 | 0.933 (0.037) | 16.901 (2.789) | 2.507 (0.077) | 0.821 (0.021) |
| sifirdan | 0.733 (0.163) | 11.222 (2.890) | 2.454 (0.130) | 0.749 (0.051) |

## Nota rulosu ölçüleri (kesilen 20 sn; aktif = > 0,3); parantezde referansa mutlak uzaklık

E1_rulo eşiği (gerçek validation rulolarının 99. yüzdeliği): 0.859, 671123 train penceresi.

| Kaynak | sureklilik | nota_suresi_s | ortalama | aktif_kare | cok_seslilik | baslangic_hizi | ortalama_perde | perde_entropisi | ton_netligi | train_max_r | E1_rulo | Rulo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| referans | 0.942 (0.000) | 0.326 (0.000) | 0.122 (0.000) | 0.898 (0.000) | 2.777 (0.000) | 9.055 (0.000) | 53.291 (0.000) | 2.583 (0.000) | 0.800 (0.000) | 0.615 (0.000) | 0 | 180 |
| gercek | 0.943 (0.001) | 0.328 (0.002) | 0.121 (0.000) | 0.901 (0.003) | 2.731 (0.046) | 8.553 (0.502) | 54.449 (1.157) | 2.397 (0.185) | 0.813 (0.013) | 0.659 (0.044) | 3 | 99 |
| besteci | 0.949 (0.006) | 0.348 (0.022) | 0.116 (0.005) | 0.765 (0.133) | 1.930 (0.847) | 5.695 (3.359) | 54.474 (1.182) | 2.243 (0.340) | 0.704 (0.096) | 0.636 (0.021) | 3 | 99 |
