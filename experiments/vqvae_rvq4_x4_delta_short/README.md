# vqvae_rvq4_x4_delta_short

**Amaç:** RVQ ×4'e ek olarak ardışık kareler arasındaki farkı (delta) koruyan kayıp: zamansal detayı artırıyor mu?

**Eğitim:** 8.000 adım. Ayarlar `config_resolved.yaml` içinde.

**Doğrulama sonucu:** L1 3,75 dB, melodi 0,71, zamansal detay 0,48 (delta kaybı belirgin fark yaratmadı). Ayrıntı: `diagnostics/metrics.json`; parça başına değerler `diagnostics/tracks.csv`; karşılaştırma `results/vqvae_run_summary.csv`; makalede §2.

**Dosyalar**
- `curves/`: eğitim ve doğrulama eğrileri.
- `diagnostics/*.wav`: doğrulama parçalarından gerçek mel (`gercek_mel`) ve VQ-VAE'den geri dönen (`vqvae`) dinleme dosyaları.
- `samples/`: eğitim sırasında kaydedilen örnekler.
- `code/`: 3 Kasım 2026'daki klasör düzenlemesinde alınan `src/` ve `configs/` kopyası. Bu deney o düzenlemeden önce eğitildiği için eğitim anındaki kod ayrıca saklanmamıştı; eğitimde kullanılan ayarların kesin kaydı `config_resolved.yaml`.

**Tanıyı yeniden çalıştırmak:** `python src/eval/vqvae_diagnostics.py --checkpoint experiments/vqvae_rvq4_x4_delta_short/checkpoints/best.pt`
