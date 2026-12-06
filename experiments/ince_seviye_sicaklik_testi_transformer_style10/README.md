# İnce seviyelerde düşük sıcaklık (eğitimsiz test)

**Tarih:** 17 Kasım 2026. **Durum:** Bitti. **Karar (ön kayıtlı kurala göre):** hiçbir aday anlamlı iyi değil; değerlendirme ayarı ince seviye sıcaklığı 1,0 olarak kalır.

Plan: `docs/sifirdan_egitim_plani.md`, "Yeni yol" bölümü, Adım A.

## Soru

Seviye merdiveninde melodi 1. ve 2. seviyeler üretilirken kayboldu. Bu seviyeleri daha düşük sıcaklıkla örneklemek melodiyi korur mu? Ç7 taraması sıcaklığı yalnız bütün seviyelerde birlikte ve yalnız yukarı denemişti.

## Ön kayıt

`on_kayit_karar_kurali.md`, sha256 `a5780ac9fa60eaf08ca0a88c7e3eea633be3bc84f89ef92664d1278375f66cdc` (`uretim.log` ilk satırında aynı).

## Kurulum

`transformer_style10` (best.pt, adım 44.000), `renderer_flow_main`, Vocos. Tam üretim, 20 sn, CFG 3, top-k 250, 0. seviye sıcaklık 1. İnce seviyeler (1–3): S10 = 1,0 (bugünkü ayar), S08 = 0,8, S06 = 0,6, S04 = 0,4. Dördü aynı seed ve etiketle başlar. 20 validation parçası (stil başına 2, `random.Random(5)`) yalnız stil etiketini ve gerçek referans kesitini verdi. Betik: `src/eval/fine_temperature_test.py`.

Kod kontrolü: seviye başına sıcaklık tensörü (1,1,1,1) ile skaler 1 aynı token'ları üretti; düşük sıcaklık yalnız ince seviyeleri değiştirdi.

## Sonuç (kör dinleme, 20 grup × 5, bütün puanlar verildi)

| gercek | S10 | S08 | S06 | S04 |
|---|---|---|---|---|
| 4,20 | 1,20 | 1,05 | 1,15 | 1,20 |

| Aday − S10 | Fark | Yüksek / eşit / düşük | p | Holm p | Anlamlı iyi |
|---|---|---|---|---|---|
| S08 | −0,15 | 1 / 15 / 4 | 0,18 | 0,54 | hayır |
| S06 | −0,05 | 3 / 13 / 4 | 0,71 | 1,0 | hayır |
| S04 | 0,00 | 2 / 14 / 4 | 0,74 | 1,0 | hayır |

Puan dağılımı: üretilen 80 kesitin 70'i 1 aldı (S10 16/20, S08 19/20, S06 17/20, S04 18/20). Gerçek kesitler 2–5 (9 tanesi 5).

Destek ölçümleri (`olcumler/ozet.json`, karara girmez):

| | gercek | S10 | S08 | S06 | S04 |
|---|---|---|---|---|---|
| Nota değişimi | 0,238 | 0,215 | 0,202 | 0,148 | 0,169 |
| Sessiz oran | 0,007 | 0,034 | 0,074 | 0,050 | 0,170 |
| 1. seviyede kullanılan kod sayısı | — | 258 | 228 | 110 | 104 |

## Yorum

- **Örnekleme ayarı sorunu çözmüyor.** Düşük sıcaklık 1. seviyedeki çeşitliliği yarıdan fazla azalttı (258 → 104 kod), nota değişimini düşürdü ve sessizliği artırdı (S04'te %17); kulakta hiçbir iyileşme yok. Ç7'deki yukarı yönlü taramayla birlikte: örnekleme ayarları (CFG, top-k, sıcaklık) melodiyi düzeltmiyor; sorun modelin öğrendiği dağılımda.
- **Taban etkisi.** Tam üretim bu dinlemede neredeyse hep 1 aldı (önceki testlerde 1,50–1,75). Bu, küçük farkların bu ölçekte görülemeyeceği anlamına gelir: bir sonraki karşılaştırmada yeni modelin fark edilmesi için tam üretimi belirgin biçimde yukarı taşıması gerekir.
- **Sınır:** tek dinleyici, tek model; takılıp kalan kesit bildirilmedi.
