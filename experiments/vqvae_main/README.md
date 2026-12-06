# vqvae_main

**Amaç:** Tek kod kitaplı (EMA VQ, 1024 kod) VQ-VAE'nin uzun eğitimi; projenin ilk token temsili.

**Eğitim:** 50.000 adım (train.log'da bitiş satırı yok; 50.000. adımdan sonra durduruldu). Ayarlar `config_resolved.yaml` içinde.

**Doğrulama sonucu:** L1 4,70 dB, melodi (chroma) 0,55, zamansal detay 0,36, 108 bit/s. Ayrıntı: `diagnostics/metrics.json`; parça başına değerler `diagnostics/tracks.csv`; karşılaştırma `results/vqvae_run_summary.csv`; makalede §2.

**Dosyalar**
- `curves/`: eğitim ve doğrulama eğrileri.
- `diagnostics/*.wav`: doğrulama parçalarından gerçek mel (`gercek_mel`) ve VQ-VAE'den geri dönen (`vqvae`) dinleme dosyaları.
- `samples/`: eğitim sırasında kaydedilen örnekler.
- `code/`: 3 Kasım 2026'daki klasör düzenlemesinde alınan `src/` ve `configs/` kopyası. Bu deney o düzenlemeden önce eğitildiği için eğitim anındaki kod ayrıca saklanmamıştı; eğitimde kullanılan ayarların kesin kaydı `config_resolved.yaml`.

**Tanıyı yeniden çalıştırmak:** `python src/eval/vqvae_diagnostics.py --checkpoint experiments/vqvae_main/checkpoints/best.pt`
