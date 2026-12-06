# Aşama 1: sesleştirici (nota → ses) ön testi

- **Plan:** `../PLAN.md` §4.
- **Ön kayıt:** `on_kayit_karar_kurali.md`. SHA-256 değeri eğitim loguna yazılır.

**Soru:** Gerçek bir parçanın notaları verildiğinde, rastgele başlangıçtan eğitilmiş bir DiT melodik müzik üretiyor mu? Bu müzik hibrit v2'den daha melodik mi?

## Hibrit v2'ye göre farklar

| | Hibrit v2 | Sesleştirici |
|---|---|---|
| Nota rulosu | Çıktı tarafı (4. bloktan MIDI-REPA) | **Girdi:** her karede Linear(88 → 768) |
| Nota rulosu dosyası | `basic_pitch_roll_25fps` (zamanı kayık, aşağıda) | `basic_pitch_roll_25fps_v2` (zamanı doğru) |
| Parametre | 120,7M | 120,1M |
| Koşul boşaltma | Stil %15 | %10 ikisi birden; kalan örneklerde stil %10 ve nota %10, bağımsız |
| CFG | Stil ↔ boş stil | (Stil + nota) ↔ (boş stil + boş nota) |
| Başlangıç | Rastgele | Rastgele |

**Aynı kalanlar:** Gizil, pencere, eğitim ayarları, 24 saat bütçe, çökme koruması, kısa deneme kapısı, üretim ayarları.

## Nota rulosu kayması (3 Aralık 2026'da bulundu)

**Ne bulundu:** Kod testinde gerçek ses, kendi notalarını beklenmedik derecede kötü takip etti. Sebebi şu:
- v2 için çıkarılan rulo, Basic Pitch karelerini `basic_pitch.constants.ANNOTATIONS_FPS = 86` kare/sn sayarak ortalamış.
- Oysa `run_inference` pencere başına 142 kareyi 36.164 örnekte (22.050 Hz) bir ilerletiyor; gerçek hız ortalama **86,58 kare/sn**. Paketin kendi `model_frames_to_time` fonksiyonu da aynı hızı veriyor.
- Çıktı da süre × 86 kareye kırpılıyor.

**Sonuç:** Eski rulo sesin gerisinde kayıyor; zamanın yaklaşık %0,7'si kadar.
- 50. saniyede yaklaşık 0,35 sn (sesle doğrudan karşılaştırınca en iyi gecikme +8/+9 kare çıktı).
- Parçanın sonunda bir saniyeden fazla.
- Ayrıca her parçanın son ~%0,7'si kapsanmıyor.

**Düzeltme:** `kod/nota_rulosu.py`.
- Çıktı gerçek kare hızıyla kırpılıyor.
- Her ham kare, gerçek başlangıç zamanına göre gizil karesine ortalanıyor.
- **Kontrol:** 3 parçada, %15 / %50 / %85 konumlarında, en iyi gecikme 0 kare (r = 0,987–0,995).

**Hibrit v2 için anlamı:** v2'nin MIDI-REPA hedefi de bu kayık ruloydu. Bu, v2'de `val_repa`'nın 0,37'de düz kalmasının muhtemel bir açıklaması. `docs/makale_deneyler.md` §4.17'ye kısıt olarak eklendi. Eski rulo, v2'nin kaydı için silinmedi.

## Adımlar

`kod/calistir.ps1` adımları sırayla çalıştırır. Her adım kaldığı yerden devam eder; konsol çıktıları `konsol/` altına yazılır.

0. `nota_rulosu.py` (4 paralel işlem, ayrı başlatılır): zamanı doğru rulolar.
1. Disk kontrolü (en az 30 GB boş alan).
2. `egit.py --hiz-testi`, sonra `egit.py`: eğitim. Kısa deneme kapısı eğitimin içinde çalışır.
3. `uret.py --asama olcum`: 99 ölçüm parçası için seslestirici, vae_tavan ve gercek kesitleri.
4. `olc.py`, `melodi_olc.py`, `olc.py --tablo`: otomatik ölçüler ve nota takibi. Karara girmez.
5. `uret.py --asama dinleme`, `sifirdan_uret.py`, `dinleme_sayfasi.py`: 20 grup × 4 kesit, port 8608.
6. Dinleme bitince: `python experiments/iki_asamali_zincir/asama1_seslestirici/kod/analiz.py --listener zeynep`

## Karar (ön kayıt §5)

- **Tek ana hipotez:** seslestirici − hibrit_v2, melodi.
- **Geçme şartı:** Wilcoxon p < 0,05 ve ortalama fark ≥ +0,5.
- **Geçerse:** Aşama 2 (besteci) ön kaydı.
- **Geçmezse:** İnce ayar yolu.

## Sonuç (4 Aralık 2026): Geçti

- **Eğitim:** 142.248 adım (24 saat). En iyi val_flow 0,9509; v2'nin en iyisi 1,0871.
- **Kör dinleme (melodi / kalite / stil):**
  - gercek 4,85 / 4,90 / 4,90
  - **seslestirici 3,95 / 3,20 / 4,25**
  - hibrit_v2 2,20 / 2,25 / 2,30
  - sifirdan 1,65 / 1,50 / 1,70
- **H1 (seslestirici − hibrit_v2, melodi):** +1,75, Wilcoxon p = 0,00055 → **Geçti**. Ayrıntı: `dinleme/sonuc_zeynep.json`.
- **Nota takibi:** F1 0,750 / kroma r 0,945. VAE tavanı 0,749 / 0,952 ile aynı düzeyde.
- **Sınırlar:**
  - Notalar gerçek parçadan geldiği için bu sonuç zincirin üst sınırıdır.
  - Tek dinleyici var ve 49/80 kesitte üç soruya aynı puan verildi.
  - Tam tablo ve yorum `docs/makale_deneyler.md` §4.19'da.
