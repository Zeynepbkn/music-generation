# Ön kayıt: ince seviyelerde düşük sıcaklık (eğitimsiz test)

**Yazıldığı an:** 17 Kasım 2026, hiçbir kesit üretilmeden önce. Özeti `uretim.log` dosyasının ilk satırında.

## Soru

Seviye merdiveninde (`../seviye_merdiveni_testi_transformer_style10/`) melodinin büyük kısmı 1. ve 2. seviyeler üretilirken kayboldu (+0,95 ve +0,50 puan). Bu seviyelerde model kararsız: kayıp 5,0–5,4 nat, doğruluk ~%7. Sıcaklık 1'de bu belirsizlik olduğu gibi örneklemeye geçiyor. İnce seviyeleri daha düşük sıcaklıkla örneklemek melodiyi korur mu?

Daha önce denenmeyen bir şey: Ç7 taraması (`docs/quality_issues_and_fixes.md`) sıcaklığı yalnız bütün seviyeler için birlikte ve yalnız yukarı (1,0 / 1,1 / 1,2) denedi.

Literatür: MusicLM'nin kaba / ince aşamalarda farklı (incede daha düşük) sıcaklık kullandığı ikincil bir kaynakta geçiyor; birincil kaynakta doğrulanmadı.

## Kurulum

- Model: `transformer_style10` (best.pt), renderer `renderer_flow_main` (seed 0), Vocos. Bugünkü değerlendirme ayarı: CFG 3, sıcaklık 1, top-k 250.
- Tam üretim (hiçbir seviye zorlanmıyor), 20 sn. 0. seviye her hâlde sıcaklık 1; 1–3. seviyeler aşağıdaki sıcaklıkla. Top-k ve CFG değişmez.
- 20 validation parçası (stil başına 2), `random.Random(5)`, track_id'ye göre sıralı listeden. Parçalar yalnız stil etiketini ve "gerçek" referans kesitini verir; üretim ses içeriğini kullanmaz.
- Hâller: gercek (parçanın ortasından 20 sn, Vocos), S10 (ince seviyeler 1,0, bugünkü ayar), S08 (0,8), S06 (0,6), S04 (0,4).
- Eşleştirme: her grupta dört üretim aynı seed ve aynı etiketle başlar; yalnız ince seviye sıcaklığı değişir.
- 20 grup, harfler rastgele, 1–5 melodi puanı, tek dinleyici. Ölçümler (`olcumler/`) yalnız destek; karara girmez.

## Karar kuralı

Her aday (S08, S06, S04) S10 ile eşleştirilmiş Wilcoxon (iki yönlü) ile karşılaştırılır; üç karşılaştırma için p değerleri Holm yöntemiyle düzeltilir.

"Anlamlı iyi" = ortalama fark en az +0,5 puan ve Holm düzeltmeli p < 0,05.

| Sonuç | Karar |
|---|---|
| En az bir aday anlamlı iyi | Anlamlı iyi olanlar arasından ortalaması en yüksek olan yeni değerlendirme ayarı olur (eşitlikte sıcaklığı yüksek olan). |
| Hiçbiri | Bugünkü ayar (1,0) kalır. |

Her iki durumda da sonraki adım (yeni veriyle yeniden eğitilen Transformer'ın eski modelle karşılaştırılması) seçilen ayarla yapılır.

Ayrıca raporlanır, karara girmez: her adayın gercek ile farkı; adaylar arası sıra.

## Sınırlar

- Düşük sıcaklık tekrar ve tekdüzelik getirebilir; yalnız melodi puanı soruluyor. Dinlerken takılıp kalan bir kesit fark edilirse not olarak yazılır.
- Tek model, tek dinleyici, 20 grup.
