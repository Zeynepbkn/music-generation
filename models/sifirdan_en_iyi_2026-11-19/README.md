# Dondurulmuş model: en iyi sıfırdan sistem (19 Kasım 2026)

Bu klasör, projenin tamamen sıfırdan eğitilmiş en iyi müzik üretim zincirinin değiştirilmeyecek kopyasıdır.
1 Aralık 2026'da kullanıcının isteğiyle oluşturuldu. Makale ve sonraki karşılaştırmalar bu dosyalara dayanır.

- Dosyalar salt okunurdur.
- Silinmez ve üzerine yazılmaz.
- `SHA256SUMS.txt`, kopyalanırken orijinallerle birebir eşleşti.

## İçerik

| Dosya | Model | Orijinal yer | Parametre |
|---|---|---|---|
| `vqvae_rvq4_x4_main_best.pt` | Mel → token: RVQ 4 seviye × 1.024 kod, zamanda ×4 | `experiments/vqvae_rvq4_x4_main/checkpoints/best.pt` | 17,7 M |
| `transformer_style10_ton_kaydirma_best.pt` | Stil → token: Transformer, 100.000. adım, val kaybı 4,7916 | `experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt` | 43,1 M |
| `renderer_flow_main_best.pt` | Token → mel: flow matching U-Net, EMA ağırlıkları | `experiments/renderer_flow_main/checkpoints/best.pt` | 14,9 M |
| `vocos_main_best.pt` | Mel → dalga formu: Vocos | `experiments/vocos_main/checkpoints/best.pt` | 13,6 M |
| `mel_stats.npz` | Mel normalizasyon istatistikleri | `data/cache/mel_stats.npz` | — |
| `transformer_config_resolved.yaml` | Transformer eğitim ayarları | `experiments/transformer_style10_ton_kaydirma/` | — |
| `ton_kaydirma_on_kayit.md` | Modeli seçtiren ön kayıt | aynı klasör | — |

## Üretim ayarı

- Yalnızca stil etiketi (`genre:<stil>`).
- CFG 3, sıcaklık 1,0, top-k 250.
- Renderer 12 Heun adımı.
- 22.050 Hz mono.

Kod: `src/generate/render.py` ve `src/models/transformer.py`; arayüz: `app/studio.py`.

## Kullanım notu

Checkpoint'lerin içindeki config'ler orijinal yolları gösterir:
- Transformer → renderer,
- renderer → VQ-VAE ve `mel_stats.npz`.

Kod bu yüzden `experiments/` altındaki orijinalleri okur. Orijinaller kaybolursa bu klasördeki dosyalar aynı yollara geri kopyalanarak sistem birebir geri kurulur.

Gelişim süreci ve sonuçlar: `docs/makale_sifirdan_model.md`.
