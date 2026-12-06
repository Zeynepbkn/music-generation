# transformer_main

**Amaç:** Projenin temel müzik üretim modeli. Decoder-only bir Transformer, RVQ token'larını MusicGen gecikme düzeninde üretiyor: 43,19M parametre, 12 katman, boyut 512, 8 kafa, 1024 token (≈ 47,6 sn) bağlam. Koşul olarak 141 etiket (62 tür, 38 enstrüman, 41 ruh hali), zamanlama bilgisi ve CFG kullanılıyor.

**Dayandığı deneyler:** Token'lar `vqvae_rvq4_x4_main`'den geliyor; dinleme dosyaları `renderer_flow_main` ile sese çevrildi.

**Eğitim:** Eğitim 42.000. adımda erken durdu; en iyi model 26.000. adımdaki (doğrulama kaybı 5,419). Eğitim kaybı 3,95'e inerken doğrulama kaybı 5,42–5,47 arasında kaldı; yani model ezberlemeye başladı. Ayarlar `config_resolved.yaml` içinde.

**Doğrulama sonucu**
- **Etiket etkisi:** Kayıp kendi etiketiyle 5,420, etiketsiz 5,446, yanlış etiketle 5,414. Etiket kazancı 0,027; tag_specificity −0,005 ≈ 0. Yani model doğru etiketi yanlış etiketten ayırt etmiyor. (`diagnostics/metrics.json`, `diagnostics/tracks.csv`)
- **Üretim** (40 istem, CFG 3, sıcaklık 1, top-k 250): Stil yoklaması doğruluğu etiketli üretimde 0,175, etiketsiz 0,075, gerçek parçalarda 0,375; şans düzeyi 0,10. (`diagnostics/sampling/cfg3_temp1_topk250/`)
- **Kör dinleme** (30 kesit, 1 dinleyici): Dinleyici gerçek ile üretilen kesitleri 30'da 27 doğru ayırdı. Müzikalite puanı gerçek kesitlerde 4,4, etiketli üretimde 2,0, etiketsiz üretimde 1,6. Etiketli üretimde stil doğruluğu 0,10. (`listening/transformer_main_cfg3_temp1_topk250_seed0/`)
- Makalede §4.

**Dosyalar**
- `curves/`: Adım başına eğitim kaybı ve her 2.000 adımdaki doğrulama ölçümleri: kayıp, perplexity, etiketsiz kayıp, etiket kazancı, doğruluk, seviye kayıpları.
- `samples/step_XXXXXXX/`: Her doğrulamada 3 tarifle üretilen 10 sn'lik örnekler (renderer ve dekoder).
- `diagnostics/gercek_tokenler/`: Gerçek token'ların renderer'dan geçmiş hali; karşılaştırma için referans.
- `diagnostics/sampling/<ayar>/`: O örnekleme ayarıyla üretilen `uretilen` (etiketli) ve `etiketsiz` wav'lar, ayrıca `generated.csv` ve `metrics.json`. Ç7 taraması çalıştırılınca diğer ayarlar ve `sampling_sweep.csv` de buraya yazılır.
- `listening/<set>/`: `key.csv` (cevap anahtarı), `set.json`, `raw_ratings_zeynep.csv` (indirilen ham cevaplar), `ratings_zeynep.csv`, `summary_zeynep.json`. Dinleyiciye açılacak sayfa yalnızca `sayfa/` klasöründe.
- `generated/`: Stüdyoda bu modelle üretilen parçalar; her parçanın ayarları kendi `info.json` dosyasında.
- `code/`: 3 Kasım 2026'daki klasör düzenlemesinde alınan `src/` ve `configs/` kopyası. Bu deney o düzenlemeden önce eğitildiği için eğitim anındaki kod ayrıca saklanmamıştı; eğitimde kullanılan ayarların kesin kaydı `config_resolved.yaml`.

**Yeniden çalıştırmak**
- Tanı: `python src/eval/transformer_diagnostics.py --checkpoint experiments/transformer_main/checkpoints/best.pt`
- Örnekleme taraması (Ç7): `python src/eval/sampling_sweep.py`
- Kör dinleme seti: `python src/eval/make_blind_listening.py --run transformer_main`
