# Hibrit v2: büyük, kararlı, MIDI-REPA'lı DiT

**Ön kayıt:** `on_kayit_karar_kurali.md`. SHA-256 değeri eğitim loguna yazılır.

**Gerekçe:**
- Hibrit v1 dinlemede sıfırdan modeli geçemedi.
- Literatür taraması darboğazın üreticinin ölçeği ve öğrenme sinyali olduğunu gösterdi (`docs/ses_sentezi_literatur_2026-12-01.md`).
- Bu deney literatürdeki "Aday A": aynı 202,6 saat veriyle şu üreticiyi deniyor:
  - ~120M parametre,
  - QK-norm, EMA ve düşük lr ile kararlı eğitim,
  - MIDI-REPA ek kaybı.

## v1'e göre farklar

| | Hibrit v1 | Hibrit v2 |
|---|---|---|
| DiT | 512 × 12, 40,9M | 768 × 16, 120,7M |
| Dikkat | — | QK-norm (RMSNorm) |
| lr | 3e-4, kosinüsle 0'a | 1e-4, kosinüsle 1e-5'e; 5.000 adım ısınma |
| Ağırlıklar | ham | EMA 0,9995 (validation, `best.pt` ve üretimde) |
| Ek kayıp | — | MIDI-REPA: 4. bloktan Basic Pitch 88 tuş, BCE × 0,5 |
| Çökme | eğitim çöktü (35,8k adım) | otomatik geri dönüş + lr yarılama (en fazla 3) |
| Bütçe | 10 sa (kullanılan 2,96 sa) | 24 sa saf eğitim |
| Validation | her 2.000 adım, sabır 8 | her 4.000 adım, sabır 10 |

Aynı kalanlar: veri, gizil, pencere, stil koşulu, örnekleme ayarları ve kısa deneme kapısı.

## Adımlar

`kod/calistir.ps1` hepsini sırayla çalıştırır. Her adım kaldığı yerden devam eder.

1. `nota_hedefi.py`: Basic Pitch nota rulosu → `data/cache/basic_pitch_roll_25fps/` (uint8, ~1,8 GB). 4 paralel işlemle çalışır.
2. `egit.py --hiz-testi`, sonra `egit.py`: hız testi ve eğitim. Kısa kapı eğitim içinde çalışır.
3. `uret.py --asama olcum` ve `sifirdan_uret.py --asama olcum`: 5 kaynaktan 100'er kesitlik ölçüm seti.
4. `olc.py`, `melodi_olc.py`, `olc.py --tablo`: ölçüm tablosu ve E1 kararı.
5. `uret.py --asama dinleme`, `sifirdan_uret.py --asama dinleme`, `dinleme_sayfasi.py`: kör dinleme sayfası, port 8607.
6. `analiz.py --listener zeynep`: ön kayıtlı karar.

## Ölçüler — literatürde hangisi, bizde nasıl

| Ölçü | Literatürde kim kullanıyor | Ne ölçer | Bizde |
|---|---|---|---|
| FAD | MusicGen (VGGish), ATTM 2026 (LAION-CLAP müzik) | Üretilen ve gerçek ses dağılımlarının uzaklığı | CLAP müzik gömmeleriyle, ATTM gibi. Az örnekte yanlı |
| KAD | KAD makalesi (ICML 2025 atölyesi); FAD'ın yansız alternatifi | Aynı soru, az örnekte güvenilir | v1 ile aynı tanım |
| CLAP skoru | MusicGen, Stable Audio, ATTM | Metne uyum | Metin yok; "<stil> music" ile stil uyumu + 10 stil arası doğruluk |
| KL-PaSST | MusicGen, AudioLDM | AudioSet etiket dağılımı benzerliği | Eşleşmiş metin yok; stilin gerçek ortalamasına KL |
| Audiobox Aesthetics (PQ/PC/CE/CU) | AudioMOS 2025, QMUL karşılaştırması | Kalite, karmaşıklık, keyif, kullanışlılık | Dördü de |
| MOS (insan) | Hepsi | Asıl karar | Kör dinleme: melodi / kalite / stil |
| Melodi ölçüleri | Projeye özel | Notalı müzik var mı, tonal mı | Basic Pitch: nota oranı, başlangıç hızı, perde entropisi, ton netliği |
| E1 ezberleme | Proje kuralı | Train'i kopyalıyor mu | v1 tanımı |

Karar yalnızca kör dinlemeden çıkar. Otomatik ölçüler raporlanır, karara girmez.

## Karardan sonra ne yapılacak? (kullanıcı kararı, 1 Aralık 2026)

- **Kural:** H1 (melodi) anlamlı pozitif çıkmazsa, sıradaki yol hazır bir müzik modelinin ince ayarı olur. Ön kayıttaki "veri büyütme" önerisinin yerini bu alır.
- **Kapsam:** Bu, kararın sonucunda ne yapılacağını belirler; analizi ve karar tablosunu değiştirmez.
- **Ön kayıt dosyası değiştirilmedi.** Özeti eğitim loguyla uyuşmalı.
- **Karşılaştırma tabanı:** En iyi sıfırdan sistem `models/sifirdan_en_iyi_2026-11-19/` altında donduruldu.

## Sonuç (2 Aralık 2026)

**Eğitim:** 24 saat, geri dönüş yok. En iyi adım 140.000, val_flow 1,0871 (2,039'dan). val_repa ~0,37'de düz kaldı.

**E1:** 100 kesitten 7'si eşiği aştı (sınır 20) → dinleme yapıldı.

**Kör dinleme** (zeynep, 20/20 grup, ortalama 1–5):

| | melodi | kalite | stil |
|---|---|---|---|
| gercek | 4,85 | 4,85 | 4,85 |
| hibrit_v2 | 2,55 | 2,55 | 2,55 |
| hibrit_v1 | 2,00 | 2,15 | 2,15 |
| sifirdan | 1,70 | 1,70 | 1,70 |

- H1 (v2 − sifirdan, melodi): +0,85; 14 grup yüksek, 4 eşit, 2 düşük; p = 0,029, Holm p = 0,057.
- H2 (kalite): aynı sayılar (80 kesitin 77'sinde üç soruya aynı puan verildi).
- **Ön kayıtlı karar: "Fark gösterilemedi"** (Holm sonrası α = 0,05 sınırının hemen üstünde).
- Not: üç soru pratikte tek bir puan gibi kullanıldığı için Holm iki özdeş testi cezalandırdı. Bu bir gözlemdir; karar değişmez.
- Kullanıcı kuralı (1 Aralık) gereği sıradaki yol: hazır bir müzik modelinin ince ayarı.

**Otomatik ölçüler** (`olcumler/olcum_tablosu.md`): hibrit_v2, üretilen sistemler arasında FAD (0,313), KAD (22,3), CLAP stil (0,299), KL-PaSST (0,41) ölçülerinde gerçeğe en yakın; melodi ölçülerinde nota oranı ve başlangıç hızında en yakın, perde entropisi ve ton netliğinde v1 biraz önde. PQ 7,50 (ACE sıfır-atış 8,30).
