# Revizyon analizleri: plan (24 Aralık 2026)

Hocanın revizyon maddelerine, **yeni model eğitmeden** cevap veren ek analizler. Dinleme sonuçları ve ilk nesnel ölçümler
görüldükten sonra planlandı; bu yüzden hepsi **keşif amaçlı (post hoc)** sayılır ve ön kayıtlı H1/H2 kararlarını değiştirmez.
Bu dosya ek analizlerin sonuçları görülmeden önce yazıldı.

| # | Soru | Veri | Yöntem |
|---|---|---|---|
| A1 | Bestecinin notaları gerçek transkripsiyonlardan nerede ayrılıyor? | 297 besteci rulosu, aynı stil etiketli 297 test rulosu (ses modeli yok) | Nota ve melodi ölçüleri, Cliff delta, sanatçıya göre kümelenmiş bootstrap, Holm |
| A2 | Yeni melodi ölçüleri işe yarıyor mu? | Yapay bozulmuş gerçek rulolar; 150 puanlı kesit | Negatif kontroller; ölçü ile puanın grup içi Spearman korelasyonu |
| A3 | Sentezleyici kusurlu notalarla ne yapıyor? | 100 test parçası (stil başına 10), 7 koşul, tabanla aynı tohum | Sahte işlem (kontrol), nota silme %25/%50, başlangıç kaydırma 50/100 ms, perde hatası %25/%50. Nota F1 (P, R) ve Audiobox PQ |
| A4 | Sentezleyici ile VAE yeniden üretimi eşdeğer mi? | 297 kesit | P/R/F1, eşleşik fark, kümelenmiş %95 GA, iki tek yönlü test (TOST), marjlar 0,02 ve 0,05 |
| A5 | Nota F1 sonucu Basic Pitch'e mi bağlı? | Aynı kesitler | Bağımsız transkripsiyon modeli YourMT3+ |
| A6 | FAD, KAD ve KL farkları anlamlı mı? | Kesit başına gömmeler | Eşleşik etiket değiştirme testi; sanatçı bırakmalı jackknife GA; Holm |
| A7 | Dinleme kararları sağlam mı? | 150 puan | SS, etki büyüklükleri, işaret testi, permütasyon, Pratt, oturum ve stil bırakma |
| A8 | Dinleyici kendi içinde tutarlı mı? | Önceki dinlemelerde iki kez puanlanan aynı kesitler | Ortalama kayma, ağırlıklı kappa, ICC |
| A9 | Bağımsız dinleme testi için kaç kişi gerekir? | A7'nin varyansları | Simülasyonla güç analizi |
| A10 | Veri nasıl dağılıyor? | tracks.csv | Stil, kaynak, sanatçı, süre |
