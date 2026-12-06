# Ölçüm tablosu (karara girmez)

referans satırı: referansın iki yarısı birbirine karşı (taban). gercek: sesleştiricinin yeniden ürettiği 99 kesitin aslı.

| Kaynak | FAD-CLAP ↓ | KAD ↓ | CLAP stil ↑ | Stil doğruluk ↑ | KL-PaSST ↓ | PQ ↑ | PC | CE ↑ | CU ↑ | E1 | Kesit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| referans | 0.154 | 2.2 | 0.337 | 0.36 | 0.50 | 7.83 | 5.42 | 7.39 | 7.81 | 2 | 180 |
| gercek | 0.143 | 6.8 | 0.279 | 0.19 | 0.46 | 7.71 | 5.60 | 7.27 | 7.68 | 2 | 99 |
| vae_tavan | 0.201 | 10.0 | 0.273 | 0.22 | 0.36 | 7.77 | 5.65 | 7.34 | 7.71 | 0 | 99 |
| seslestirici | 0.389 | 26.1 | 0.251 | 0.15 | 0.40 | 7.87 | 5.64 | 7.22 | 7.75 | 0 | 99 |
| hibrit_v2 | 0.331 | 25.9 | 0.299 | 0.33 | 0.39 | 7.50 | 5.57 | 7.22 | 7.44 | 7 | 100 |
| sifirdan | 0.724 | 161.3 | 0.242 | 0.27 | 0.58 | 6.88 | 4.75 | 6.12 | 7.03 | 16 | 100 |

## Nota takibi (Basic Pitch, verilen notalara karşı; 25 kare/sn, kesilen 20 sn)

| Kaynak | Kare F1 (eşik 0,3) ↑ | Kroma korelasyonu ↑ | Kesit |
|---|---|---|---|
| gercek | 0.953 | 0.994 | 99 |
| vae_tavan | 0.749 | 0.952 | 99 |
| seslestirici | 0.750 | 0.945 | 99 |

## Melodi ölçüleri (Basic Pitch); parantezde referansa mutlak uzaklık

| Kaynak | nota_orani | baslangic_hizi | perde_entropisi | ton_netligi |
|---|---|---|---|---|
| referans | 0.896 (0.000) | 14.112 (0.000) | 2.584 (0.000) | 0.800 (0.000) |
| gercek | 0.900 (0.004) | 14.402 (0.289) | 2.402 (0.182) | 0.813 (0.013) |
| vae_tavan | 0.952 (0.056) | 17.604 (3.492) | 2.501 (0.083) | 0.825 (0.025) |
| seslestirici | 0.943 (0.047) | 15.569 (1.456) | 2.574 (0.010) | 0.823 (0.023) |
| hibrit_v2 | 0.933 (0.037) | 16.901 (2.789) | 2.507 (0.077) | 0.821 (0.021) |
| sifirdan | 0.733 (0.163) | 11.222 (2.890) | 2.454 (0.130) | 0.749 (0.051) |
