# renderer_flow_main

**Amaç:** VQ-VAE dekoderi hızlı değişimleri yumuşattığı için ses boğuk çıkıyordu. Bu deneyde aynı token'lardan mel üreten bir Flow Matching U-Net eğitildi: 14,87M parametre, 12 adımlı Heun örnekleyici, EMA ağırlıklar.

**Dayandığı deney:** `vqvae_rvq4_x4_main` (dondurulmuş kod kitapları ve token'lar).

**Eğitim:** 100.000 adım, en iyi doğrulama kaybı 0,2375. Ayarlar `config_resolved.yaml` içinde.

**Doğrulama sonucu** (299 parça, iki sisteme de aynı gerçek token'lar verildi):

| Sistem | L1 (dB) | Melodi | Zamansal detay |
|---|---|---|---|
| VQ-VAE dekoderi | 3,22 | 0,82 | 0,45 |
| Flow renderer | 4,49 | 0,75 | 0,99 |

Ayrıntı: `diagnostics/metrics.json`, `diagnostics/tracks.csv`; makalede §3.

**Dosyalar**
- `curves/`: eğitim ve doğrulama eğrileri.
- `diagnostics/*.wav`: her parça için `gercek_mel`, `renderer` ve `vqvae_decoder` dinleme dosyaları.
- `samples/`: eğitim sırasında kaydedilen örnekler.
- `code/`: 3 Kasım 2026'daki klasör düzenlemesinde alınan `src/` ve `configs/` kopyası. Bu deney o düzenlemeden önce eğitildiği için eğitim anındaki kod ayrıca saklanmamıştı; eğitimde kullanılan ayarların kesin kaydı `config_resolved.yaml`.

**Tanıyı yeniden çalıştırmak:** `python src/eval/renderer_diagnostics.py --checkpoint experiments/renderer_flow_main/checkpoints/best.pt`
