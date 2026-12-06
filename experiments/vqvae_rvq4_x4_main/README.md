# vqvae_rvq4_x4_main

**Amaç:** Kısa denemelerde en iyi çıkan RVQ ×4 yapısının uzun eğitimi. Projede kullanılan token temsili bu; token'lar `data/cache/tokens/vqvae_rvq4_x4_main/` altında.

**Eğitim:** 150.000 adım. Ayarlar `config_resolved.yaml` içinde.

**Doğrulama sonucu:** L1 3,00 dB, melodi 0,83, zamansal detay 0,47, 861 bit/s, 4 × 1024 kod, 21,5 kare/s. Ayrıntı: `diagnostics/metrics.json`; parça başına değerler `diagnostics/tracks.csv`; karşılaştırma `results/vqvae_run_summary.csv`; makalede §2.

**Dosyalar**
- `curves/`: eğitim ve doğrulama eğrileri.
- `diagnostics/*.wav`: doğrulama parçalarından gerçek mel (`gercek_mel`) ve VQ-VAE'den geri dönen (`vqvae`) dinleme dosyaları.
- `diagnostics/polyphony_analysis.csv`: çok seslilik analizi (`peaks` sütunu çok sesliliği ölçmüyor, kullanılmamalı).
- `samples/`: eğitim sırasında kaydedilen örnekler.
- `code/`: 3 Kasım 2026'daki klasör düzenlemesinde alınan `src/` ve `configs/` kopyası. Bu deney o düzenlemeden önce eğitildiği için eğitim anındaki kod ayrıca saklanmamıştı; eğitimde kullanılan ayarların kesin kaydı `config_resolved.yaml`.

**Tanıyı yeniden çalıştırmak:** `python src/eval/vqvae_diagnostics.py --checkpoint experiments/vqvae_rvq4_x4_main/checkpoints/best.pt`
