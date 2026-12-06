| `hibrit_gizil_pilotu` | Hibrit yol pilotu: dondurulmuş ACE-Step VAE gizilinde sıfırdan flow matching DiT (stil koşullu), sıfırdan sistemle ve ace_sifir ile kör dinleme | `transformer_style10_ton_kaydirma`, `hazir_model_pilotu` (ace_sifir) | Ön kayıt taslağı (24 Kasım 2026); LoRA v3 ve kullanıcı onayı bekleniyor | — |
# Deneyler

Her deney kendi klasöründe durur ve ürettiği her şey o klasörün içindedir. Bir dosyanın hangi deneye ait olduğu, bulunduğu klasörden anlaşılır.

## Bir deney klasöründe neler var

| Dosya / klasör | İçerik |
|---|---|
| `README.md` | Deneyin amacı, neye dayandığı, nasıl çalıştırıldığı ve sonucu |
| `config.yaml` | Deneyin ayarları; yeniden çalıştırmak ya da değiştirmek için düzenlenen dosya. Bu düzenden önce eğitilen deneylerde yalnızca `config_resolved.yaml` var. |
| `config_resolved.yaml` | Eğitimin gerçekte kullandığı ayarlar: komut satırı değişiklikleri, etiket listesi, git hash, torch sürümü |
| `code/` | Eğitim başladığı andaki `src/` ve `configs/` kopyası |
| `train.log` | Eğitim ve doğrulama adımlarının tüm satırları |
| `curves/` | `train_curves.csv` (eğitim kaybı, adım başına) ve `val_curves.csv` (her doğrulama adımındaki ölçümler). Eğitim sırasında her doğrulamada güncellenir. |
| `checkpoints/` | `best.pt` (en iyi doğrulama kaybı) ve `last.pt` (devam etmek için) |
| `tensorboard/` | TensorBoard kayıtları: `tensorboard --logdir experiments/<deney>/tensorboard` |
| `samples/step_XXXXXXX/` | Her doğrulama adımında kaydedilen dinleme örnekleri |
| `diagnostics/` | Doğrulama setindeki tanı sonuçları: `metrics.json`, `tracks.csv` (parça başına), ses dosyaları; Transformer için ayrıca `sampling/<ayar>/` |
| `listening/<set>/` | Kör dinleme seti: cevap anahtarı, puanlar ve analiz; `sayfa/` dinleyiciye açılan tek klasördür |
| `generated/<ad>/` | Bu deneyin checkpoint'iyle sonradan üretilen parçalar (stüdyo ya da `generate_track.py`) |

Test seti hiçbir deneyde kullanılmadı. Bütün sayılar doğrulama setinden alındı; test seti en sondaki tek değerlendirmeye ayrıldı.

## Deney listesi

| Deney | Model | Dayandığı deney | Durum | Doğrulama sonucu (kısa) |
|---|---|---|---|---|
| `vqvae_main` | VQ-VAE, tek kod kitabı (EMA) | — | 50.000 adım | L1 4,70 dB, melodi 0,55 |
| `vqvae_ema_short` | VQ-VAE, EMA VQ, kısa | — | 8.000 adım | L1 5,09 dB, melodi 0,31 |
| `vqvae_fsq_short` | VQ-VAE, FSQ, kısa | — | 8.000 adım | L1 5,19 dB, melodi 0,28 |
| `vqvae_rvq4_x8_short` | VQ-VAE, RVQ 4 seviye, ×8, kısa | — | 8.000 adım | L1 4,21 dB, melodi 0,63 |
| `vqvae_rvq4_x4_short` | VQ-VAE, RVQ 4 seviye, ×4, kısa | — | 8.000 adım | L1 3,79 dB, melodi 0,71 |
| `vqvae_rvq4_x4_delta_short` | VQ-VAE, RVQ ×4 + delta kaybı, kısa | — | 8.000 adım | L1 3,75 dB, melodi 0,71 |
| **`vqvae_rvq4_x4_main`** | VQ-VAE, RVQ 4 seviye, ×4 | — | 150.000 adım | **L1 3,00 dB, melodi 0,83** (seçilen token temsili) |
| **`renderer_flow_main`** | Flow Matching renderer | `vqvae_rvq4_x4_main` | 100.000 adım | Zamansal detay 0,45 → 0,99, melodi 0,75 |
| **`transformer_main`** | Transformer, 141 etiket | `vqvae_rvq4_x4_main` token'ları, `renderer_flow_main` | Erken durdu, 42.000 (en iyi 26.000) | Kayıp 5,419; etiketi takip etmiyor (tag_specificity −0,005) |
| `transformer_style10` | Transformer, yalnızca 10 stil etiketi | `transformer_main` ile aynı | Erken durdu, 60.000 (en iyi 44.000) | Kayıp 5,381. Stil yoklaması 0,175 → 0,400. 40 prompt'ta nota değişimi 0,151 → 0,195 (p = 0,001), ton netliği 0,125 → 0,172; kulakla 10 parçada fark duyulmadı (melodi 1,6 / 1,7). Sessizlik artışı kararsız. `tag_specificity` ≈ 0. |
| `transformer_style10_yari_veri` | Transformer, style10 + eğitim verisinin yarısı (öğrenme eğrisi) | `transformer_style10` | Erken durdu, 34.000 (en iyi 18.000) | Kayıp 6,008 (tam veri 5,381, +0,63 nat): **veri önemli**. Ses ölçümleri kötüleşmedi (nota değişimi 0,202 / 0,195, p = 0,69). |
| `transformer_style10_dropout02` | Transformer, style10 + dropout 0,2 (Ç9) | `transformer_style10` | Başlatılmadı: karar "veri önemli"; Ç9 veri büyütüldükten sonra | — |
| `vocos_main` | Vocos vocoder (Griffin-Lim yerine, Ç1) | Gerçek 22 kHz ses ve mel'i (token modellerinden bağımsız) | 200.000 adım (en iyi 190.000) | Kör dinlemede Griffin-Lim'e karşı 25 / 12 / 3 (p = 0,00003); log-STFT 0,737 → 0,685. Varsayılan vocoder oldu. |
| `kaba_seviye_testi_transformer_style10` | Ölçüm + kör dinleme, eğitim yok: 0. seviye gerçek, 1–3 üretilen | `transformer_style10` | Bitti (40 kesit ölçüm, 20 grup dinleme) | Melodi puanı: gerçek 3,60, kaba gerçek 2,75, üretilen 1,75. Kaybın ~%54'ü 0. seviyede; sonuç kısmi → iki aşamalı model |
| `asama2_ince_seviye_modeli` | 2. aşama, 1. tasarım: çift yönlü maskeli doldurma (1–3. seviye, 0. seviyenin tamamını görerek) | Büyüyen train seti (2.635 parça) | Bırakıldı (28.200. adım) | Ara kontrol eşiği sağlanmadı (10.000. adımda 1. seviye 6,697, eşik 6,5). Teşhis: ince seviye bilgisi parça içi tekrarlarda (`teshis/`). Ön kayıtlı karar kuralı bu klasörde. |
| `asama2_nedensel_ince_seviye_modeli` | 2. aşama, 2. tasarım: 1–3. seviye soldan sağa, 0. seviye çift yönlü kodlayıcıyla tamamen görülüyor | Büyüyen train seti | Bitti (60.000 adım, en iyi 56.000; kör dinleme 40 grup) | Validation 1–3. seviye 5,03 / 5,39 / 5,70 (eski 5,42 / 5,67 / 5,97). Melodi puanı gerçek 3,58, eski 2,45, yeni 2,40; yeni − eski −0,05 (p = 0,83). Ön kayıtlı karar: **fark gösterilemedi**, 1. aşamaya geçilmedi. |
| `seviye_merdiveni_testi_transformer_style10` | Ölçüm + kör dinleme, eğitim yok: 0 / 0–1 / 0–2 / 0–3. seviye gerçek, gerisi üretilen; ayrıca yalnız 0. seviye | `transformer_style10` | Bitti (20 grup × 5 hâl, kör dinleme) | Melodi puanı: 0–3 gerçek 3,35; 0–2 gerçek 3,60; 0–1 gerçek 3,10; yalnız 0 gerçek 2,15; ince seviyesiz 1,45. Kayıp 1. seviyede (+0,95, p = 0,003) ve 2. seviyede (+0,50, p = 0,008); 3. seviye melodiyi etkilemiyor. |
| `sifirdan_adim1_kisa_vqvae_denemeleri` | Kısa VQ-VAE'ler (8.000 adım): taban, seviye bırakma (D1), D1 + kroma hedefi (D2); ölçüm + kulak kontrolü | 2.635 parçalık train seti | Bitti (9 grup kulak kontrolü) | Yalnız 0. seviye kroma korelasyonu taban 0,483, D1 + D2 0,714. Kulakta yalnız 0. seviye taban 1,11, aday 1,22 (p = 1,0): **doğrulanmadı**. |
| `sifirdan_adim1b_kisa_renderer_denemeleri` | Üç kısa renderer (10.000 adım): taban 0–3, taban yalnız 0, aday yalnız 0; kör dinleme | Adım 1'in VQ-VAE'leri | Bitti (18 grup × 4 hâl) | Melodi puanı gerçek 4,00, T4 2,83, T0 2,11, A0 2,06. Geçerlilik T4 − T0 +0,72 (p = 0,010); karar A0 − T0 −0,06 (p = 0,76): **tek seviyede toplama fikri kapandı**, tam eğitim başlatılmadı. |
| `ince_seviye_sicaklik_testi_transformer_style10` | Eğitimsiz: tam üretimde 1–3. seviyeler sıcaklık 1,0 / 0,8 / 0,6 / 0,4; kör dinleme | `transformer_style10` | Bitti (20 grup × 5) | Melodi puanı gerçek 4,20; 1,20 / 1,05 / 1,15 / 1,20. Hiçbir aday anlamlı iyi değil (Holm p ≥ 0,54): **ayar 1,0 kalır**. Düşük sıcaklık çeşitliliği azaltıp sessizliği artırdı. |
| `harmonik_vurmali_olcum_transformer_main` | Ölçüm, eğitim yok: melodi/vuruş dengesi | `transformer_main` kesitleri | Bitti (ölçüm + kör dinleme, 50 kesit) | Melodi Transformer'da kayboluyor: melodi puanı 4,2 → 1,7, uğultu 1,9 → 4,1; nota değişimi 0,25 → 0,15. Davul baskın değil. |
| `nota_degisimi_dogrulama_transformer_style10` | Ölçüm, eğitim yok: nota değişiminin yeni kesitlerde kulakla doğrulanması | `transformer_main`, `transformer_style10` | Bitti (ölçüm + kör dinleme, 40 kesit) | Nota değişimi yeni kesitlerde melodiyi izliyor (ρ = +0,54, p = 0,002), ton netliği de (+0,66). Kulakla 10 parçada style10 ≈ main (melodi 1,7 / 1,6). |
| `ornekleme_dinleme_transformer_style10` | Dinleme, eğitim yok: Ç7'nin top-k kapalı ayarları tabana karşı | `transformer_style10` tarama kesitleri | Bitti (kör dinleme, 60 kesit) | Top-k kapalı ayarlar kulakla anlamlı biçimde iyi değil (melodi 1,50 → 1,75 / 1,95, p = 0,10 / 0,13); uğultu 60 kesitin 54'ünde 4–5. Taban ayar kaldı. |
| `hazir_model_pilotu` | 2. yol pilotu: ACE-Step 1.5 turbo + LoRA (200 train parçası × 60 sn), sıfır-atış ve sıfırdan modelle kör dinleme | `transformer_style10_ton_kaydirma` (karşılaştırma) | Bitti (23 Kasım 2026). v1 **Bozulma**: LoRA kaliteyi −1,7, stili −1,75 düşürdü; ace_sifir sıfırdan modelden belirgin iyi. v2 (alpha = rank, erken durdurma, otomatik eleme) **Fark gösterilemedi**: ep100 yarım güç stilde +0,45, Holm p = 0,28. v3 (3.001 parça, yarım güç) **Tam veri kazanç getirmedi**: v3 − v2 stil −0,05; arayüzde varsayılan v2 | — |
| `veri_kontrolleri` | Model değil: veri hazırlık kontrolleri | — | — | Griffin-Lim kontrolü, temizlik dinlemesi, kalite basamakları |

Deneyler arası karşılaştırma tabloları: `results/vqvae_run_summary.csv`, `results/renderer_run_summary.csv`, `results/transformer_run_summary.csv`. Hepsi `python src/eval/export_metrics.py` ile yeniden üretilir; aynı komut her deneyin `curves/` klasörünü de `train.log` dosyasından yeniden yazar.

## Yeni deney nasıl açılır

1. `experiments/<yeni_ad>/` klasörünü aç. Temel ayarları `configs/<model>.yaml` dosyasından `config.yaml` olarak kopyala, `run_name` değerini klasör adıyla aynı yap ve yalnızca denenen şeyi değiştir.
2. Bu klasöre deneyin amacını yazan bir `README.md` ekle.
3. Eğitimi başlat: `python src/train/train_<model>.py --config experiments/<yeni_ad>/config.yaml`. Kod kopyası, checkpoint'ler, eğriler ve örnekler kendiliğinden bu klasöre yazılır.
4. Tanı betiklerine checkpoint'i vermek yeterli; sonuçlar aynı deneyin `diagnostics/` klasörüne gider. Örnek: `python src/eval/transformer_diagnostics.py --checkpoint experiments/<yeni_ad>/checkpoints/best.pt`.
