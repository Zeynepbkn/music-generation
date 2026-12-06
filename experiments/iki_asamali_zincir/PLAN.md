# Plan: iki aşamalı zincir (besteci → sesleştirici)

3 Aralık 2026'da kullanıcıyla birlikte yazıldı. Bu dosya uyulacak plandır.

- **Değişiklik kuralı:** Plandan sapan her değişiklik önce kullanıcıya sorulur. Onaydan sonra en alttaki "Değişiklik günlüğü"ne tarihiyle yazılır.
- **Ön kayıtlar:** Her aşamanın ön kaydı (`on_kayit_*.md`) bu plandan türetilir ve eğitimden önce yazılır. Ön kayıt ile bu plan çelişirse eğitim başlamaz; çelişki kullanıcıya sorulur.

## 1. Amaç

Sıfırdan yolda melodiyi anlaşılır hale getirmek. Bunun için iş ikiye bölünür:
- **Besteci:** Stilden nota rulosu üretir.
- **Sesleştirici:** Nota rulosunu sese çevirir.

Arayüzde kullanıcı yine yalnızca stil seçer. Zincir arka planda çalışır: stil → besteci → nota rulosu → sesleştirici → ACE VAE → ses.

## 2. Dayanak

| Konu | Kaynak |
|---|---|
| Hibrit v2 (stil → ses, 120,7M, MIDI-REPA): melodi 2,55; sıfırdan 1,70; Holm p = 0,057, "fark gösterilemedi" | `experiments/hibrit_v2_repa/README.md`, `docs/makale_deneyler.md` §4.17 |
| Az veride melodi, uçtan uca sesten değil, sembolik bir ara katmanla sağlanıyor | `docs/az_veriyle_sifirdan_literatur_2026-12-03.md` |
| Aynı faktörize zincir: ses → transkripsiyon → besteci → MIDI koşullu sesleştirici | Wave2Midi2Wave (Hawthorne ve diğ., ICLR 2019); MIDI-DDSP (ICLR 2022); Spectrogram Diffusion (2022); YuE2 (2026) |
| Aleyhte bulgu: aynı piyano verisinde uçtan uca MelNet, Wave2Midi2Wave'e %62,3 tercih edildi | MelNet (arXiv 1906.01083) |
| Nota çıkarıcı Basic Pitch kulakla kabul edildi (10 kesitte 7 takip ediyor, 3 kısmen, 0 kopuk). pYIN başarısızdı. Ana melodi eşlikten ayrılamadı | `experiments/basic_pitch_secilen36/`, `experiments/secilen_kayitlar_nota_kontrolu/` |
| Önceki nota ve kroma rehberi pilotları başarısızdı, ama çok küçüktü (75 sn veri / 300 adım; 240k parametre / 2.000 adım). Bu yolu çürütmezler | `experiments/nota_rehber_pilot/`, `experiments/chroma_rehber_pilot/` |

## 3. Sıra ve kapılar

```
Aşama 1: Sesleştirici + ön test (gerçek notalarla)
   │  geçti mi? (§4.6)
   ├─ hayır → iki aşamalı yol kapanır → ince ayar yolu (kullanıcı kararı, 1 Aralık 2026)
   └─ evet  → Aşama 2: Besteci + bütün zincirin testi
                 │  geçti mi? (ayrı ön kayıt)
                 ├─ evet  → zincir arayüze eklenir, makaleye girer
                 └─ hayır → sonuç raporlanır → ince ayar yolu
```

- Her aşamadaki eğitim yalnızca kullanıcının onayıyla başlar.
- Aşama 1 geçse bile Aşama 2 kendiliğinden başlamaz; önce Aşama 2'nin ön kaydı yazılır ve onaylanır.

## 4. Aşama 1: Sesleştirici (nota → ses)

### 4.1 Soru

Gerçek bir parçanın notaları verildiğinde, sıfırdan eğitilmiş sesleştirici kulakta melodik müzik üretiyor mu? Bu müzik v2'den belirgin biçimde daha melodik mi?

### 4.2 Veri (yeni çıkarma yok)

- **Bölünme:** train 3.001 parça / 202,6 sa, validation 299. Mühürlü test hiçbir aşamada okunmaz.
- **Gizil:** `data/cache/ace_vae_latents/<split>/<track_id>.npy`. ACE-Step 1.5 VAE, 25 kare/sn, 64 kanal, donmuş. v1 ve v2 ile aynı.
- **Nota rulosu:** `data/cache/basic_pitch_roll_25fps/<split>/<track_id>.npy`, `(kare, 88)`, uint8. Gizillerle aynı karelere hizalı.
  - 88, Basic Pitch'in kendi çıktısıdır: piyano aralığı, MIDI 21–108 (A0–C8). Rulo daraltılmaz, kromaya indirilmez.
  - Tam çok sesli rulodur: melodi + eşlik + bas. Ana melodi ayrılmaz.
- **Pencere ve örnekleme:** 30 sn (750 kare). Stil/sanatçı dengeli örnekleme, v2 ile aynı.

### 4.3 Model

v2 mimarisi, aynı boyut:
- 768 genişlik, 16 blok, 12 kafa, ~120,7M parametre.
- QK-norm, adaLN-single, rectified flow.

**Farklar:**

| | Hibrit v2 | Sesleştirici |
|---|---|---|
| Nota rulosu | Çıktı tarafı: 4. bloktan REPA tahmini | **Girdi:** her karede `Linear(88 → 768)`, gizil girdisine eklenir |
| REPA başlığı | Var | **Yok** |
| Koşul boşaltma | Stil %15 | Stil ve nota bağımsız boşaltılır (oranlar §4.4'te) |
| Başlangıç | Rastgele | **Rastgele** (kullanıcı kararı, 3 Aralık 2026). v2 ağırlıkları kullanılmaz |

- Nota boşken nota girdisi sıfır olur ve öğrenilen bir "boş nota" vektörü eklenir.

### 4.4 Eğitim

- **v2 ile aynı ayarlar:**
  - AdamW (0,9 / 0,95), wd 0,01, lr 1e-4.
  - 5.000 adım ısınma, sonra kosinüsle 1e-5'e iniş.
  - bf16, grad clip 1,0, EMA 0,9995, batch 16.
  - Validation her 4.000 adımda, EMA ağırlıklarıyla; sabır 10.
- **Bütçe:** 24 saat saf eğitim. `max_steps = min(300.000, floor(24 sa / adım süresi))`.
- **Koşul boşaltma:**
  - Örneklerin %10'unda stil ve nota birlikte boşaltılır (koşulsuz model).
  - Kalan örneklerde stil %10, nota %10 olasılıkla, birbirinden bağımsız boşaltılır.
- **Kayıp:** Yalnızca flow MSE.
- **Validation kaybı:** Notalar verilmişken ölçülür. `best.pt` en düşük validation kaybına sahip olandır.
- **Çökme koruması:** v2 ile aynı (1,3 kat, 3 kayıt üst üste, `last.pt`'ye dönüş + lr yarılama, en fazla 3 kez).
- **Kısa deneme kapısı:** v2 ile aynı (2. saatten sonraki ilk validation, 10 kesit, PQ eşiği), farkla: kesitler validation notalarıyla üretilir.

### 4.5 Üretim

- EMA `best.pt`, Euler 50 adım.
- 30 sn üretilir, 5–25 sn arası tutulur, mono.
- **CFG 3:** koşullu (stil + nota) ve tamamen koşulsuz (ikisi boş) arasında. Dinlemeden önce sabit, ayar taraması yok.
- **Nota kaynağı:** İlgili validation parçasının ortadaki 30 saniyesinin Basic Pitch rulosu. Tutulan 5–25 sn, gerçek kesitin ortadaki 20 saniyesiyle aynı zaman aralığıdır.

### 4.6 Kör dinleme ve karar

**Gruplar:**
- 20 grup: stil başına 2 validation parçası, yeni bir `random.Random` tohumuyla seçilir. Tohum ön kayıtta sabitlenir; önceki dinlemelerin tohumlarından (53, 59) farklıdır.
- Seçim önceliği:
  1. hiçbir istemde ya da dinlemede kullanılmamış parçalar,
  2. bunlar yetmezse yalnızca hazır model pilotunda istem olarak kullanılmış, hiç dinlenmemiş parçalar.
- v1 ve v2 dinlemesinde kullanılmış parçalar seçilmez.
- 3 Aralık sayımı: newage'de hiç kullanılmamış parça yok, istem parçası 7 tane var. electronic'te 4, other'da 2 kullanılmamış parça var. Kural her stile yeter.

**Kesitler:** Her grupta 4 kesit. Harfler her grupta yeniden karıştırılır. -20 LUFS, 44,1 kHz mono.

| Kesit | Ne |
|---|---|
| gercek | Parçanın ortadaki 20 sn'si |
| seslestirici | Aynı parçanın notalarıyla sesleştirici |
| hibrit_v2 | `experiments/hibrit_v2_repa/checkpoints/best.pt`, yalnızca stil, seed 100 + n |
| sifirdan | Dondurulmuş en iyi sıfırdan sistem, yalnızca stil, seed 100 + n |

**Sorular:** Önceki dinlemelerle aynı; melodi, kalite, stil (1–5).

**Tek ana hipotez (Holm yok):**
- **H1:** seslestirici − hibrit_v2, melodi.
- Grup başına fark, iki yönlü Wilcoxon, α = 0,05. En az 16 tam grup gerekir.

**Karar:**

| Sonuç | Karar |
|---|---|
| H1 anlamlı pozitif ve ortalama fark ≥ +0,5 | **Geçti** → Aşama 2'nin ön kaydı hazırlanır |
| H1 anlamlı pozitif ama fark < +0,5 | **Küçük:** raporlanır; Aşama 2'ye geçilip geçilmeyeceğine kullanıcı karar verir |
| H1 anlamlı değil | **Geçmedi:** iki aşamalı yol kapanır → ince ayar |
| H1 anlamlı negatif | **Daha kötü:** yol kapanır → ince ayar |

**Raporlanan, karara girmeyen:**
- seslestirici − hibrit_v2: kalite ve stil.
- seslestirici − sifirdan: üç soru.
- Her kaynak − gercek.
- §4.7'deki ölçüler.

### 4.7 Otomatik ölçüler (karara girmez)

- **Ölçüm seti:**
  - 100 kesit: stil başına 10 validation parçası, dinleme gruplarına girmeyenlerden, ortadaki 30 sn.
  - Sesleştirici bu parçaların notalarıyla üretir.
  - v2 ve sıfırdan için v2'nin mevcut ölçüm kesitleri kullanılır.
- **v2 ile aynı ölçüler:** FAD-CLAP, KAD, CLAP stil ve doğruluk, KL-PaSST, Audiobox PQ/PC/CE/CU, Basic Pitch melodi istatistikleri.
- **Yeni, nota takibi:** Üretilen sese Basic Pitch yeniden uygulanır ve çıkan rulo girdi rulosuyla karşılaştırılır:
  - kare düzeyinde nota F1 (eşik 0,5),
  - kroma korelasyonu.
- **Nota takibi tavanı:** Aynı ölçüm, gerçek sesin ACE VAE'den geçirilmiş haliyle de yapılır. Bu, ulaşılabilecek en iyi değeri gösterir.
- **E1 ezberleme:** Raporlanır. Melodi gerçek parçadan geldiği için validation parçasına benzerlik beklenen bir durumdur. E1 yalnızca train'e yakınlık için yorumlanır.

### 4.8 Sınırlar (makaleye girecek)

- **Ön test, zincirin tamamını değil yalnızca seslendirmeyi ölçer.** Gerçek notalar, beste yükünü modelden alır.
- **Dinleyici gercek ile seslestirici kesitinin aynı melodiyi taşıdığını fark edebilir.** Harfler karışık olsa da bu, körlüğü kısmen bozar.
- **Tek dinleyici, 20 grup.** Yalnızca büyük farklar gösterilebilir.
- **Validation parçaları model seçiminde kullanılır.** Bu yüzden sonuç bağımsız bir test değildir.

### 4.9 Kapsam ifadesi (makale)

- **Üretici:** "Sesleştirici aynı 202,6 saatlik veriyle rastgele başlangıçtan eğitildi."
- **Hazır ve donmuş bileşenler:**
  - ACE-Step VAE: ses kodlayıcı/çözücü.
  - Basic Pitch: nota çıkarıcı.
  - CLAP, PaSST ve Audiobox: yalnızca ölçüm.
- **Sınır:** Sistem "tamamen sıfırdan" diye sunulmaz.

## 5. Aşama 2: Besteci (stil → nota)

Bu bölüm yalnızca Aşama 1 geçerse ayrıntılandırılır. Ayrıntılar ayrı bir ön kayda yazılır ve kullanıcıyla birlikte karar verilir.

**Sabit olanlar:**
- **Besteci:** Ses görmez; yalnızca nota ruloları üzerinde eğitilir.
- **Çıktı:** Sesleştiricinin girdisiyle aynı biçim, `(kare, 88)`, 25 kare/sn.
- **Ayrı ara kontrol:** Bestecinin rulosu basit bir piyano sesiyle de dinlenir. Böylece bir sorun notalardan mı seslendirmeden mi kaynaklanıyor, ayrılabilir.
- **Son dinleme:**
  - Kesitler: gercek, zincir (besteci → sesleştirici), hibrit_v2, sifirdan.
  - Ana hipotez: zincir − hibrit_v2, melodi.

**Aşama 2'de birlikte karar verilecekler:**
1. **Temsil:** 25 kare/sn rulo mu, nota olayları (REMI benzeri token) mı?
2. **Model türü ve boyutu.**
3. **Veri:** Yalnızca kendi verimizin Basic Pitch notaları mı, yoksa açık MIDI verisi de (POP909, Lakh) mi eklenecek? Mühürlü validation/test bundan etkilenmez.
4. **Augmentation:** Perde kaydırma (±), zaman esnetme.
5. **Nota çıkarıcı:** Yarım kalan `yourmt3_karsilastirma` dinlemesi puanlanıp YourMT3+ daha iyi çıkarsa, besteci verisi onunla mı çıkarılacak?

## 6. Uyulacak kurallar

1. **Eğitim onayı:** Hiçbir eğitim kullanıcı onayı olmadan başlamaz.
2. **Ön kayıt:** Her eğitimden önce yazılır. SHA-256 değeri eğitim loguna yazılır. Eğitim başladıktan sonra ön kayıt değiştirilmez; gerekirse tarihli bir "Değişiklik" notu eklenir.
3. **Dinlemeden sonra:** Ayar taraması, yeniden üretim ya da kesit seçimi yapılmaz.
4. **Körlük:** Otomatik ölçüler dinleme bitene kadar kullanıcıya gösterilmez.
5. **Veri ayrımı:** Mühürlü test okunmaz. Validation/test ayrımı değişmez. Yeni veri yalnızca train'e girer.
6. **Silme:** `models/sifirdan_en_iyi_2026-11-19/` asla silinmez ya da değiştirilmez. Silme işlemleri yalnızca kullanıcı onayıyla yapılır.
7. **Kayıt:** Her deney kendi klasöründe tutulur (config, kod, checkpoint, eğriler, ölçümler, dinleme). Sonuçlar `docs/makale_deneyler.md`'ye işlenir.
8. **Disk:** Eğitimden önce en az 30 GB boş alan kontrol edilir.

## 7. Klasör düzeni

```
experiments/iki_asamali_zincir/
  PLAN.md                     bu dosya
  asama1_seslestirici/        config.yaml, on_kayit_karar_kurali.md, kod/, checkpoints/, olcumler/, dinleme/, README.md
  asama2_besteci/             (yalnızca Aşama 1 geçerse)
```

## 8. Takvim (tahmini)

| Adım | Süre |
|---|---|
| Aşama 1: kod, kod testleri, ön kayıt (kullanıcıya gösterilir) | ~yarım gün |
| Hız testi + eğitim | ~24–26 sa |
| Ölçüm ve dinleme kesitleri üretimi, ölçümler | ~2–3 sa |
| Kör dinleme | kullanıcı |
| Analiz, rapor, karar | ~1 sa |
| Aşama 2 (koşullu) | ön kayıtta belirlenecek |

## Değişiklik günlüğü

- 3 Aralık 2026: Plan oluşturuldu. Kullanıcı kararları:
  - rastgele başlatma,
  - tam 88 tuş rulo,
  - tek ana hipotez (seslestirici − v2, melodi),
  - dinlemede 4 kesit (gercek, seslestirici, hibrit_v2, sifirdan).
- 3 Aralık 2026, kod yazılırken çıkan zorunlu değişiklikler (kullanıcı "yaz ve otomatik başlat" dedi; hepsi `asama1_seslestirici/on_kayit_karar_kurali.md`'de):
  - **Nota rulosu yeniden çıkarıldı.** v2'nin rulosu Basic Pitch karelerini 86 kare/sn sayıyordu; gerçek hız 86,58. Bu yüzden rulo sesin gerisinde kayıyordu (50. saniyede ~0,35 sn). Yeni rulo `data/cache/basic_pitch_roll_25fps_v2` (`kod/nota_rulosu.py`). Kontrol: en iyi gecikme 0, r = 0,99.
  - **Ölçüm seti 99 kesit.** newage'de dinlemeden sonra yalnızca 9 validation parçası kalıyor.
  - **Nota takibi eşiği 0,3** (planda 0,5). Ortalanmış olasılıklar nadiren 0,5'i geçiyor.
  - **KL-PaSST stil ortalaması** bütün gerçek kesitlerden alınıyor. newage için referansta parça kalmıyor.
  - **Parametre sayısı 120,1M** (planda ~120,7M). REPA başlığı çıktı, yerine nota girişi girdi.
- 4 Aralık 2026, **Aşama 1 sonucu: Geçti.**
  - H1 melodi farkı +1,75 (15 grupta yüksek, 5 eşit, 0 düşük), Wilcoxon p = 0,00055.
  - Ortalama melodi puanları: gercek 4,85, seslestirici 3,95, hibrit_v2 2,20, sifirdan 1,65.
  - Ayrıntılar `asama1_seslestirici/README.md` ve `docs/makale_deneyler.md` §4.19'da.
  - Sonraki adım: Aşama 2'nin ön kaydı, §5'teki maddeler kullanıcıyla birlikte kararlaştırılarak yazılır. Eğitim onaysız başlamaz.
- 4 Aralık 2026, **Aşama 2 kararları** (§5 maddeleri, kullanıcıyla):
  1. **Temsil ve model:** Rulo difüzyonu. v2 DiT gövdesi (~120M), rectified flow; çıktı 88 kanallı rulo, 25 kare/sn. Sebep: sesleştirici Basic Pitch'in yumuşak olasılık rulolarıyla eğitildi (ilk 50 train parçasında ortalama 0,118, taban ~0,05, değerlerin %2,4'ü > 0,3). Nota token'ı + Transformer seçilseydi keskin notalar bu girdiyle uyuşmazdı.
  2. **Veri:** Yalnızca kendi verimiz (3.001 train parçası, Basic Pitch rulosu `basic_pitch_roll_25fps_v2`). POP909 ve Lakh yok: temiz MIDI bizim rulolara benzemiyor ve bizim stillerle etiketli değil.
  3. **Augmentation:** 12 tonun hepsine rastgele transpozisyon (−5…+6 yarım ses), kenardan taşan satırlar rulo taban değeriyle doldurulur. Zaman esnetme yok.
     - Dayanak: Polyffusion (Min ve ark., ISMIR 2023, arXiv 2307.10304) ve Fine-Grained Guidance (arXiv 2410.08435) 12 ton kullanıyor.
     - Zaman esnetmenin güncel üretim makalelerinde kanıtı bulunamadı.
     - Hiçbir makale augmentation'ı tek başına ölçmüyor.
  4. **Nota çıkarıcı:** Basic Pitch'te kalınıyor; sesleştirici onunla eğitildi. YourMT3 dinlemesi Aşama 2 için gerekli değil.
  5. **Geçme şartı:** Aşama 1 ile aynı. Zincir − hibrit_v2 melodi ≥ +0,5 ve Wilcoxon p < 0,05; 20 grup × 4 kesit, tek ana hipotez.
  - **Ön kontrol (kullanıcı onayıyla eklendi):** Eğitimsiz bir kontrol, `asama2_besteci/on_kontrol/`.
    - Sesleştiriciye 99 ölçüm parçasının değiştirilmiş ruloları verilir: ±2/±4/±6 kaydırılmış ve 0/1 keskinleştirilmiş.
    - Ölçülenler: nota takibi F1 ve PQ.
    - Bu kontrol transpozisyon aralığını (3. madde) ve rulo biçimini (1. madde) yeniden belirleyebilir. Karar kuralı `on_kontrol/on_kayit.md`'de.
    - Sebep: Polyffusion ve FGG temiz, vuruş ızgarasındaki piyano MIDI'si kullanıyor; bizim rulo miks kayıt transkripsiyonu. Maman ve ark. (TASLP 2025, DOI 10.1109/TASLP.2024.3507553) ses tarafında ±2 kullanıyor.
  - **Makaledeki çerçeve:** Wave2Midi2Wave (Hawthorne ve ark., ICLR 2019) tipi iki aşamalı ayrıştırma + Polyffusion tipi rulo difüzyonu + DiT (Peebles ve Xie, 2023) + rectified flow (Liu ve ark., 2023).
- 4 Aralık 2026, **ön kontrol sonucu** (`asama2_besteci/on_kontrol/olcumler/sonuc.md`, ön kayıt SHA `a1ebeeb4…`):
  - Hiçbir kaydırma güvenli değil. Yukarı kaydırmada PQ yaklaşık −0,4; aşağıda −1,2 ile −2,2 arası.
  - Keskin rulo F1 0,29.
  - Bu yüzden 3. madde (augmentation) değişti: **transpozisyon yok**.
  - 1. madde doğrulandı: besteci yumuşak rulo üretir.
  - Kullanıcı kararı: miks transkripsiyonuyla devam; kaynak ayırma, ileride bir seçenek olarak duruyor.
- 4 Aralık 2026, **Aşama 2 ön kaydı ve kodu yazıldı** (`asama2_besteci/`). Kod testinden çıkan, kullanıcı onayına sunulan üç uygulama ayrıntısı (eğitim onayıyla kesinleşir):
  1. **Kısa deneme kapısına nota şartı eklendi.** Öğrenmemiş besteci (24 adım) yalnızca ses şartıyla kapıdan geçti (PQ 6,17 ≥ 5,93). Yeni şart: 10 rulonun en az 5'inin zamansal sürekliliği, validation rulolarının 1. yüzdeliğinden düşük olmamalı (kod testinde 0,873). Öğrenmemiş besteci ~0 verdi ve kapıda kaldı.
  2. **Piyano kontrolünde sade ton kullanılıyor.** Projede sample tabanlı bir piyano sentezleyici yok. Önceki nota kontrollerinin tonu (`src/data/note_extraction.synthesize`) kullanılıyor; gerçek piyano tınısı değil.
  3. **Dinleme tohumları 200 + n.** Önceki dinlemeler aynı stil sırasıyla 100 + n kullandı; aynı tohumla hibrit v2 ve sıfırdan kesitleri birebir tekrar ederdi.

- 4 Aralık 2026, **Aşama 2 eğitimi kullanıcı onayıyla başladı** (19:09). Yukarıdaki üç ayrıntı bu onayla kesinleşti.
- 4 Aralık 2026 21:51, **Aşama 2 kısa deneme kapısında kaldı** (16.000. adım, saf eğitimin 2,65. saati). Ses şartı geçti (PQ 7,62 ≥ 5,93; sessiz/NaN 0/10). Nota şartı kaldı: sürekliliği ≥ 0,873 olan rulo 0/10 (0,33–0,66). Ön kayıt §3 gereği eğitim durdu; karar "kısa denemede başarısız". 5 Aralık teşhisi (karara girmez): örnekleme ayarları (adım, CFG) sonucu değiştirmiyor; rulolarda uzun süreli yapı var ama notalar kareden kareye gerçeğe göre yaklaşık 2,6 kat fazla titriyor. Ayrıntı: `docs/makale_deneyler.md` §4.21. Sonraki adım kullanıcıya soruldu (ön kayda göre ince ayar yolu ya da kayıtlı bir sapmayla eğitime devam).
- 5 Aralık 2026, **Sapma 1 (kullanıcı onayıyla): eğitime devam.** Kullanıcı ikinci yolu seçti. Kayıt: `asama2_besteci/sapma_kaydi_1.md`, SHA-256 `767db631bbe16d1751baea91dfe43bf241f572339dd8fbdcea7a828fd58795b1`. Eğitim last.pt'den (16.000. adım) sürer. Aynı kapı saf eğitimin 8. ve 16. saatlerinde yeniden çalışır; geçmezse (8. saatte: 0/10, ses şartı kaldı ya da süreklilik ortancası yükselmedi) eğitim durur. İlk kapının "başarısız" kararı geri alınmaz, makalede sapmayla birlikte raporlanır. Ön kaydın geri kalanı (§4–§8) değişmez.
- 5 Aralık 2026 01:04, **kullanıcı kararı: Sapma 1 iptal, Aşama 2 baştan.** Kullanıcı devam eden eğitimi durdurdu (17.900. adım). İlk denemenin bütün dosyaları (kontrol noktaları, log, eğriler, kapı çıktıları, sapma kaydı) silindi. Ön kayıt sürüm 2 (SHA-256 `7fef22321f4bc4f7d9d7b86564b0afca2242f8fda3887b892170996f789bb2ab`): 2. saat kapısı kaldırıldı; saf eğitimin her 12 saatinde (12. saat ve son) "öğrenme var mı" kontrolü. Şart: 10 rulonun süreklilik ortancası > öğrenmemiş modelin en yüksek değeri; değilse durur. Ses PQ yalnızca raporlanır. Geri kalan her şey aynı. Ayrıntı: ön kayıt §3 ve §9, `docs/makale_deneyler.md` §4.21.
- 5 Aralık 2026, **kullanıcı kararı: izleme eklendi, Aşama 2 yeniden baştan.** Sürüm 2'nin 01:17'deki koşusu durduruldu (ilk validation'a ulaşmadan), dosyaları silindi. Eğitime her validation'da süreklilik izlemesi eklendi (`egriler/sureklilik.csv`, karara girmez). Kontrol şartı aynı. Ön kayıt SHA-256 `765655cbb559f12ae237aeec61179068da8f25f4a240a1763dc485bb168f621d` (§3 izleme satırı, §9 ikinci başlangıç notu).
- 6 Aralık 2026 00:12, **Aşama 2 eğitimi bitti.** Bütçe doldu: 135.903 adım, 22,4 sa saf eğitim, en iyi val_flow 0,25094 (son adım), geri sarma yok. 12. ve 24. saat "öğreniyor mu?" kontrolleri geçti (süreklilik ortancası 0,938 ve 0,941 > 0,010).
- 6 Aralık 2026, **Aşama 2 kör dinleme: "Daha kötü" → ince ayar yolu.** Melodi: zincir 2,00, hibrit v2 3,25 (fark −1,25; 0/4/16; p = 0,0003). Sıfırdan modelle fark yok (2,15; p = 0,87). Piyano kontrolü: besteci notaları 2,40, gerçek notalar 4,00 (p = 0,0014). Ön kayıda göre zincir arayüze eklenmez; sonraki adım ince ayar yolu (PLAN §3). Ayrıntı: `docs/makale_deneyler.md` §4.21, `asama2_besteci/dinleme/sonuc_zeynep.json`.
- 6 Aralık 2026, **kullanıcı kararı: zincir arayüze eklendi (deneysel).** Ön kayıttaki "zincir arayüze eklenmez" kuralını kullanıcı değiştirdi. Zincir, stüdyoda "İki aşamalı zincir (deneysel)" yolu olarak duruyor (`app/zincir_uret.py`, çıktılar `generated/`). Ayar dinleme testiyle aynı: besteci ve sesleştirici best.pt, 20 sn. Sayfada dinleme sonucu uyarı olarak yazıyor. Dinleme kararı ("Daha kötü") değişmez.
