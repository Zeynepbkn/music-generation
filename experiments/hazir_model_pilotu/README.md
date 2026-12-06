# Hazır model pilotu: ACE-Step 1.5 ince ayarı (2. yol)

**Durum (23 Kasım 2026):** Pilot bitti, kör dinlemenin kararı **Bozulma** (en alttaki Sonuç bölümü). **LoRA v2 bitti, karar "Fark gösterilemedi"** (aşağıda "v2 sonucu"). v2'nin ön kaydı `v2/on_kayit_v2.md` (sha256 `aa29fa61…`). v2'de üç değişiklik var:
- alpha = rank,
- validation kaybıyla erken durdurma,
- adaylar önce otomatik ölçüyle eleniyor (PQ ve KAD), dinlemeye yalnızca en iyi 2 aday giriyor.

Zincir `kod/v2_calistir.ps1` ile çalışıyor, ilerleme `v2/uretim_v2.log` dosyasında.

**v2 ölçü kontrolü** (yeni dinleme yok, `v2/olcumler/kontrol.json`):

| Koşul | PQ | KAD |
|---|---|---|
| gercek | 7,79 | 8,7 |
| sifirdan | 7,06 | 162,9 |
| ace_sifir | 8,15 | 99,4 |
| ace_lora | 7,74 | 59,5 |
| tani_yarim | 8,17 | 97,3 |
| tani_ep20 | 7,78 | 50,8 |

- **S1 geçti.** PQ iki çiftte de kulakla aynı yönde. Puanlanan 80 kesitte PQ ile kalite puanı arasındaki Spearman korelasyonu ρ = 0,42 (p = 0,0001).
- **S2 geçmedi.** KAD, tam güçteki LoRA'yı ince ayarsız modelden daha yakın buluyor (59 < 99). Muhtemelen KAD gerçekten dağılım yakınlığını ölçüyor: LoRA veriye yaklaşmış ama kaliteyi kaybetmiş. Yarım güçte (97) ise neredeyse ince ayarsız model gibi.
- **Ön kayıt kuralının sonucu:** Adaylar PQ'ya göre sıralanacak. Dinlemesiz kapanış kuralı (S2'ye bağlı) uygulanmayacak.

**v2 sonucu (23 Kasım 2026):**

*Eğitim* (`v2/lora/val_kaybi.csv`, `erken_durdurma.json`):
- Validation kaybı epoch 0'da 1,215, epoch 5'te 0,778, epoch 100'de 0,738.
- Kayıp 100 epoch boyunca çok az da olsa düşmeyi sürdürdü, bu yüzden erken durdurma tetiklenmedi. 50. epoch'tan sonraki iyileşme 0,002'den az.
- b = 100. Adaylar epoch 25, 50 ve 100 × ölçek {0,25, 0,5, 0,75, 1,0} oldu, toplam 12 aday. b+5 ve b+10 epoch'ları yok.

*Otomatik eleme* (40 sıralama istemi, `v2/olcumler/siralama.json`):

| Aday | PQ | KAD |
|---|---|---|
| ace_sifir | 8,12 | 97,5 |
| ep025 g025 / g050 / g075 / g100 | 8,15 / 8,18 / 8,11 / 7,88 | 91,5 / 74,4 / 65,9 / 61,1 |
| ep050 g025 / g050 / g075 / g100 | 8,17 / 8,17 / 8,11 / 7,68 | 100,6 / 85,8 / 74,0 / 69,4 |
| ep100 g025 / g050 / g075 / g100 | 8,17 / 8,19 / 8,13 / 7,71 | 99,3 / 81,9 / 73,8 / 69,5 |

- **Tam güç (g100):** Kalite yine düşüyor. ep050 ve ep100 PQ eşiğinin (8,12 − 0,25) altında kaldı.
- **0,75 güce kadar:** PQ ince ayarsız modelle aynı düzeyde, KAD ise belirgin şekilde daha düşük, yani veriye daha yakın.
- **Ezberleme:** E1 bütün adaylarda geçti.
- **Seçim:** PQ'ya göre ep100_g050 ve ep025_g050.

*Son kör dinleme* (20 grup, hepsi tam; `v2/dinleme/sonuc_zeynep.json`):

| Koşul | Kalite | Stil |
|---|---|---|
| gercek | 4,75 | 4,60 |
| v2_ep100_g050 | 4,00 | 4,00 |
| v2_ep025_g050 | 3,70 | 3,75 |
| ace_sifir | 3,55 | 3,55 |

- **B testleri (aday − ace_sifir, stil):**
  - ep100_g050: +0,45 (8 grupta yüksek, 9 eşit, 3 düşük), p = 0,14, Holm p = 0,28.
  - ep025_g050: +0,20, p = 0,54.
  - İkisi de anlamlı değil.
- **K koruması (kalite):** İkisi de geçti (+0,45 ve +0,15).
- **Karar: Fark gösterilemedi.** Ön kayda göre:
  - aynı ayarlarla tam veride (3.001 parça) tek deneme yapılacak,
  - arayüze ace_sifir girecek.
- **v1'e göre:** Bozulma giderildi. Yarım güçteki LoRA artık ince ayarsız modelden kötü değil, ortalamada biraz önde.
- **Gerçek müziğe göre:** Bütün koşullar hâlâ gerçek müziğin altında (p < 0,05).
- **Not:** ace_sifir'in puanı bu testte (3,55) pilottakinden (4,15) düşük. İstemler ve karşılaştırılan koşullar farklı olduğu için yalnızca aynı test içindeki farklar yorumlanmalı.
- **Arayüz kararı (kullanıcı, 23 Kasım 2026):** Ön kayıt arayüze ace_sifir'i öneriyordu. Bunun yerine `app/studio.py` içindeki "Hazır model" yolunda varsayılan LoRA v2 (ep100, 0,5 güç) oldu; ince ayarsız model de seçilebiliyor. Gerekçe: v2 ince ayarsız modelden kötü değil, ortalamada önde. Bu bir ürün tercihi; makalede üstünlük iddia edilmiyor.

**LoRA v3, tam veri (23 Kasım 2026 19:54 – 24 Kasım 04:08):**
- **Ön kayıt:** `v3/on_kayit_v3.md` (sha256 `04203d36…`).
- **Eğitim:** Bütün 3.001 train parçasının ortadaki 60 saniyesiyle, v2 ayarları ve erken durdurmayla. En fazla 20 epoch.
- **Aday:** b checkpoint'i, 0,5 güç.
- **Son dinleme:** Yeni 20 istemde gerçek, ace_sifir, v2 ve v3 (port 8605).
- **Disk:** Veri 250 parçalık parçalar hâlinde tensöre çevrilip FLAC'lar siliniyor. Yalnızca en iyi checkpoint saklanıyor.
- **Zincir:** `kod/v3_calistir.ps1`; ilerleme `v3/uretim_v3.log` dosyasında.

**LoRA v3 sonucu (24 Kasım 2026): Tam veri kazanç getirmedi.**

*Eğitim:*
- 20 epoch'un tamamı sürdü, erken durdurma tetiklenmedi.
- Validation kaybı epoch 1'de 0,7510, epoch 20'de 0,7245. v2'nin en iyisi 0,7382'ydi.
- b = 20.

*Otomatik kontrol* (40 sıralama istemi):

| Koşul | PQ | KAD | E1 |
|---|---|---|---|
| ace_sifir | 8,12 | 97,5 | 0/40 |
| v2 | 8,19 | 81,9 | 0/40 |
| v3 | 8,21 | 75,7 | 0/40 |

Güvenlik koşulu geçti.

*Son kör dinleme* (20 yeni grup, `v3/dinleme/sonuc_zeynep.json`):

| Koşul | Kalite | Stil |
|---|---|---|
| gercek | 4,50 | 4,25 |
| v3 | 3,85 | 3,85 |
| v2 | 3,75 | 3,90 |
| ace_sifir | 3,35 | 3,45 |

- **B1 (v3 − ace_sifir, stil):** +0,40 (10 grupta yüksek, 4 eşit, 6 düşük), p = 0,22, Holm p = 0,44. Anlamlı değil.
- **B2 (v3 − v2, stil):** −0,05 (3 grupta yüksek, 13 eşit, 4 düşük), p = 0,71. v3 ile v2 kulakta neredeyse aynı.
- **K:** Geçti (kalite +0,50).
- **Karar:** v3'ün stil ortalaması v2'nin altında kaldı (3,85 < 3,90). Ön kayda göre karar "**Tam veri kazanç getirmedi**"; arayüzde varsayılan v2 kalır.
- **v2'nin tekrarı** (raporlanan, karar dışı): Yeni istemlerde v2 − ace_sifir farkı stilde +0,45 (p = 0,12), kalitede +0,40 (p = 0,13). Bu, v2 testindeki farkın (+0,45 / +0,45) neredeyse aynısı. İki bağımsız testte yön ve büyüklük tutarlı, ama ikisinde de anlamlı değil. İki testi birleştirmek önceden planlanmadığı için yalnızca keşif amaçlı yorumlanabilir.
- **Gerçek müziğe göre:**
  - Kalitede üç model de gerçek müziğin altında (p ≤ 0,012).
  - Stilde v2 (p = 0,23) ve v3 (p = 0,20) gerçek müzikten ayırt edilemedi; ace_sifir edildi (p = 0,017). Bu karşılaştırma karar dışı.
- **Yorum:** 15 kat veri, kayıpta küçük bir iyileşme ve KAD'da veriye biraz daha yakınlık getirdi, ama kulakta fark yaratmadı. Yarım güçteki LoRA'nın etkisi 200 parçada doymuş görünüyor.

**Yerel yama:** `tools/ACE-Step-1.5/acestep/training/dataset_builder_modules/preprocess_audio.py` sesi `torchaudio.load` yerine soundfile ile okuyor. torchaudio 2.11 yalnızca torchcodec ile okuyor, o da Windows'ta FFmpeg DLL'leri istiyor. Aynı (kanal, örnek) float32 tensörü veriyor.

**Teknik hata (sonuç görülmeden düzeltildi):** İlk hız testi (00:40) Side-Step'in güvenli kök kuralı yüzünden başarısız oldu, ama 0 koduyla çıktı. "100 epoch" satırı geçersiz sayıldı, adaptör ya da ses üretilmemişti. Betikler düzeltildi: Side-Step proje kökünden çalışıyor, başarı `final/` klasörünün oluşmasıyla ölçülüyor, LoRA'nın gerçekten yüklendiği denetleniyor. Hız testi yeniden çalıştı (epoch 103–109 sn), kural yine 100 epoch verdi.

## Soru

Önceden eğitilmiş güncel bir müzik modeli, bizim verimizle kısa bir LoRA ince ayarından sonra:

1. **Uyarlanıyor mu?** Stilimize, sıfır-atış (ince ayarsız) hâlinden daha uygun müzik üretiyor mu?
2. **Sıfırdan modelden iyi mi?** 1. yolun bugünkü en iyi modelinden (`transformer_style10_ton_kaydirma`) melodi ve ses kalitesinde önde mi?

Bu bir **pilot**. Amacı tam eğitimin buna değip değmediğine karar vermek. Tam eğitim, ancak ön kayıtlı kural "uyarlanıyor" derse yapılır.

## Neden ACE-Step 1.5

Literatür taraması (21 Kasım 2026, sohbette) iki aday çıkardı: ACE-Step 1.5 ve Stable Audio 3. ACE-Step 1.5 önce deneniyor, çünkü:

- Lisansı MIT. Resmî LoRA eğitim yolu var (Side-Step, `acestep/training_v2`).
- 16 GB, LoRA eğitimi için resmî alt sınır. Kartımız RTX 5060 Ti 16 GB.
- Sözsüz eğitim destekleniyor ("All Instrumental"). Hugging Face'te sözsüz ambient ve gitar LoRA örnekleri var.

Stable Audio 3 (Small Music / Medium, Stability Community License) **B bölümü** olarak, aynı protokolle, bu pilotun sonucundan sonra denenir.

## Kurulum (proje ortamını bozmadan)

| Ne | Nerede | Not |
|---|---|---|
| ACE-Step 1.5 kodu | `tools/ACE-Step-1.5` (commit `ca1e85fe`) | `tools/` gitignore'da |
| Ayrı Python ortamı | `tools/acestep_env` | `--system-site-packages`: projenin torch 2.11+cu130'u kullanılır (RTX 50 serisi cu128 ve üstünü ister). ACE-Step `transformers<4.58` istiyor, projede 5.9 var; bu yüzden ayrı ortam. Kısıt dosyası: `tools/acestep_constraints.txt` |
| Ağırlıklar | `tools/ACE-Step-1.5/checkpoints` | `acestep-v15-turbo` (DiT, 2B), `vae`, `Qwen3-Embedding-0.6B`. Toplam 6,0 GB. Söz/meta üreten 5 Hz dil modeli indirilmedi: verimiz sözsüz ve açıklamaları biz veriyoruz |

Turbo seçildi (base ya da XL değil): Resmî LoRA arayüzü turbo üzerinde eğitiyor. Turbo 8 adımda üretiyor. XL SFT 20 GB, base ise ek 4,8 GB tutuyor.

## Koşullar

Her koşul aynı 40 istemle (stil başına 4) çalıştırılır. İstemler mühürlü **validation** parçalarından seçilir. Test seti kullanılmaz.

| Kod | Ne | Koşullama |
|---|---|---|
| `gercek` | Validation parçasının kendi sesi, ortadan 20 sn (kaynak dosyadan) | — |
| `sifirdan` | 1. yolun en iyisi: `transformer_style10_ton_kaydirma` best + renderer + Vocos (22 kHz). CFG 3, sıcaklık 1, top-k 250 | Yalnız stil etiketi |
| `ace_sifir` | ACE-Step 1.5 turbo, ince ayarsız | Açıklama metni (aşağıda) |
| `ace_lora` | ACE-Step 1.5 turbo + bizim LoRA'mız | Aynı açıklama metni, aynı seed |

**Açıklama metni (caption):** Parçanın etiketlerinden kurulur: `"<stil>, instrumental, <enstrümanlar>, <ruh hâli>"`. Örnek: `"jazz, instrumental, piano, saxophone, relaxing"`. Eğitimde train parçasının etiketleri, üretimde istemin (validation parçasının) etiketleri kullanılır. Böylece `ace_sifir` ile `ace_lora` tam olarak aynı metni görür. `sifirdan` model yalnız stil etiketiyle eğitildiği için yalnız stil alır. Bu asimetri bilinerek kabul edildi ve raporlanır.

**Süre:** Her sistem 30 sn üretir. Ölçüm ve dinleme için 5–25. saniye kesilir. Böylece giriş ve çıkış kenarları atılır.

## LoRA eğitim verisi (yalnız train)

- Stil başına 20 parça, toplam 200 parça. Sanatçı başına stil içinde en fazla 2 parça. Seçim `random.Random(0)`, parçalar `track_id` sırasıyla.
- Her parçadan ortadan **60 sn** kesit, 44,1 kHz stereo FLAC. Yaklaşık 3,3 saat ses.
- Stil payları bilerek **eşit** tutuldu (pilot, stil uyarlamasını ölçüyor). Train'in mühürlü stil payları tam eğitimde korunacak.
- Validation ve test sanatçıları train'de zaten yok (mühür kuralı).

## LoRA ayarları (Side-Step "fixed" modu, resmî önerilen)

| Ayar | Değer |
|---|---|
| Model | `turbo` |
| Adaptör | LoRA, rank 64, alpha 128, dropout 0,1 (Side-Step varsayılanı) |
| Optimizer / lr | AdamW, 1e-4, ısınma 100 adım |
| Batch | 1, gradient birikimi 4 |
| Bellek | Gradient checkpointing açık, gerekirse kodlayıcıyı CPU'ya taşıma |
| Epoch | 50+ şarkı için önerilen 50–100 aralığında. Kesin sayı duman testinde ölçülen hıza göre seçilir: eğitim en fazla 8 saat sürecek şekilde, ≤ 100. Sayı, hiçbir LoRA çıktısı dinlenmeden `uretim.log`'a yazılır |
| Kullanılan adaptör | **Son epoch**. Ara checkpoint'ler arasından dinleyerek seçim yapılmaz |
| Üretim | Turbo varsayılanları: 8 adım, shift 3. Seed = 1000 + istem sırası. `ace_sifir` ile aynı |

## Ölçümler (40 istem, destekleyici)

Hepsi `olcumler/` klasörüne parça başına kaydedilir. Kesitler 22.050 Hz mono'ya indirilerek ölçülür.

1. **Melodi ölçüleri** (`src/eval/audio_measures.py`): nota değişimi, ton netliği, sessiz pay. Nota değişimi, ton netliğiyle birlikte raporlanır.
2. **CLAP stil doğruluğu** (`laion/larger_clap_music`): Her stilin merkezi, istem olarak seçilmeyen validation parçalarının orta 20 sn'sinden hesaplanır. Bir kesit, kendi stilinin merkezine en yakınsa doğru sayılır. Ayrıca kendi stil merkezine kosinüs benzerliği (sürekli değer) kaydedilir.
3. **Ezberleme kontrolü:** Her üretimin, LoRA'nın 200 eğitim kesitine en yüksek CLAP benzerliği. Karşılaştırma için aynı ölçü gerçek validation kesitleri için de hesaplanır (doğal taban).

## Kör dinleme (karar burada)

- 20 grup: Her stilden 40 istemin ilk 2'si. Her grupta 4 kesit (gercek, sifirdan, ace_sifir, ace_lora), harfler W X Y Z, grup başına rastgele sıra. Hepsi −20 LUFS'a eşitlenir, 44,1 kHz'e çevrilir.
- Her kesit için üç soru, 1–5: **Melodi** (ne kadar duyuluyor), **Ses kalitesi** (temiz mi, bozulma var mı), **Stile uygunluk** (grubun başında yazan stile ne kadar uyuyor).
- Sayfa `listening_server.py` ile sunulur. Her cevapta proje klasörüne otomatik kaydedilir. Koşullar dinleme bitene kadar gizli kalır.

Karar kuralı ve eşikler: `on_kayit_karar_kurali.md` (SHA-256 özeti `uretim.log`'un ilk satırında).

## Adımlar ve komutlar

Komutlar proje kökünden çalışır. `ACE` = `tools/acestep_env/Scripts/python`.

| Adım | Ne | Komut |
|---|---|---|
| 0 | Duman testi: 1 kesit üret, süre ve VRAM ölç | `$ACE kod/acestep_uret.py --kosul ace_sifir --limit 1 --cikti duman_testi` |
| 1 | İstemleri ve LoRA eğitim verisini seç ve hazırla | `python kod/hazirla.py` |
| 2 | `ace_sifir` üretimi (40 istem) | `$ACE kod/acestep_uret.py --kosul ace_sifir` |
| 3 | `sifirdan` üretimi (40 istem) | `python kod/sifirdan_uret.py` |
| 4 | LoRA ön işleme ve eğitim | `kod/lora_egit.sh` |
| 5 | `ace_lora` üretimi | `$ACE kod/acestep_uret.py --kosul ace_lora --lora lora/final` |
| 6 | Ölçümler | `python kod/olc.py` |
| 7 | Dinleme sayfası ve sunucu | `python kod/dinleme_sayfasi.py`, sonra `listening_server.py` |
| 8 | Analiz ve karar | `python kod/analiz.py --listener zeynep` → `dinleme/sonuc_zeynep.json` |

3–7. adımlar `kod/calistir.ps1` ile tek seferde, editörden bağımsız bir işlem olarak çalışır. Biten adımları atlar, ilk hatada durur. Konsol çıktıları `konsol/` klasörüne yazılır:

```
Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\hazir_model_pilotu\kod\calistir.ps1'
```

## Uygulamada netleşenler (sonuç görülmeden)

- **Lofi:** Train'de yalnızca 13 lofi sanatçısı var. Sanatçı başına 2 parça sınırıyla 19 parça çıktı. Lofi için sınır 3'e çıkarıldı (aynı sıra). Diğer stiller 2'de kaldı.
- **Dinleme sunumu:** Bütün kesitler 44,1 kHz **mono** olarak sunulur. Stereo genişlik, sıfırdan modeli (mono) kalite sorusunda baştan dezavantajlı yapmasın diye.
- **ACE-Step üretim ayarları** (kütüphane varsayılanları, `kesitler/<koşul>/uretim.csv`): guidance 7, DCW düzeltmesi açık (double, haar), çıkış normalizasyonu −1 dBFS tepe. Duman testinde 30 sn kesit yaklaşık 2 sn'de üretildi, en yüksek VRAM 6,4 GB.

## Klasör

| Yol | İçerik |
|---|---|
| `kod/` | Bu deneyin bütün kodu |
| `istemler.json`, `lora_veri.csv` | Seçilen 40 istem ve 200 eğitim parçası |
| `lora_veri/` | 60 sn eğitim kesitleri ve açıklamaları (ön işlemeden sonra silinebilir, yeniden üretilir) |
| `lora_tensor/` | Side-Step ön işleme çıktıları |
| `lora/` | Adaptör checkpoint'leri, TensorBoard, `egitim.log` |
| `kesitler/<koşul>/` | Her koşulun 40 kesiti (30 sn ham + 20 sn kesit) |
| `olcumler/` | `kesitler.csv` (kesit başına bütün ölçüler), `ozet.json` |
| `dinleme/` | `sayfa/` (dinleyiciye açılan tek klasör), `cevap_anahtari.json`, `puanlar_<dinleyici>.csv`, `sonuc.json` |
| `uretim.log` | Her adımın satırları. İlk satır ön kaydın SHA-256 özeti |

## Bilinen sınırlar

- **Ön eğitim verisi:** ACE-Step'in hangi verilerle eğitildiği tam açık değil. FMA ya da Jamendo içeriyorsa `ace_sifir` validation parçalarına benzer şeyler görmüş olabilir. Makalede belirtilecek. Ezberleme kontrolü yalnızca bizim LoRA verimize karşı yapılıyor.
- **Bant genişliği farkı:** `sifirdan` 22 kHz, ACE-Step 48 kHz üretir. Kalite puanı sistemlerin bugünkü hâlini karşılaştırır. Bu bilerek böyle.
- **Tek dinleyici, 20 grup:** Önceki deneylerde olduğu gibi. Küçük farkları göremeyebilir; 10 parçalık bir "fark yok" sonucu farkın olmadığına kanıt sayılmaz.
- **Kısa eğitim:** 3,3 saatlik pilot verisi, train'in (202,6 sa) %2'si. Olumsuz sonuç "LoRA işe yaramaz" değil, "bu ayarla bu kadar veri yetmedi" demektir.
- **Eşit stil payı** pilot için seçildi. Tam eğitimde mühürlü paylar kullanılır.

## Sonuç

**Karar (ön kayıt kuralı, 22 Kasım 2026): Bozulma.** LoRA modelin sesini bozdu; uyarlama iddia edilmez. Kaynak: `dinleme/sonuc_zeynep.json`, puanlar `dinleme/puanlar_zeynep.csv` (zeynep, 20 tam grup).

Ortalama puanlar (1–5):

| Koşul | Melodi | Kalite | Stil |
|---|---|---|---|
| gercek | 4,70 | 4,75 | 4,65 |
| ace_sifir | 4,15 | 4,15 | 4,35 |
| ace_lora | 2,45 | 2,45 | 2,60 |
| sifirdan | 2,10 | 1,90 | 2,10 |

- **A1** (ace_lora − ace_sifir, stil): −1,75; 17 grupta düşük, 0'da yüksek; Holm p = 0,0008. Anlamlı ve **negatif**.
- **A2** (ace_lora − sifirdan, melodi): +0,35, Holm p = 0,29. **A3** (kalite): +0,55, Holm p = 0,27. İkisi de anlamlı değil.
- **K1** geçmedi: kalite farkı −1,70 (eşik −0,5), 15 grupta düşük, 0'da yüksek. **E1** geçti: ezberleme yok.
- Raporlanan (karar dışı): ace_sifir sıfırdan modelden üç soruda da açıkça iyi (+2,05 / +2,25 / +2,25, p ≤ 0,0003). Gerçek müzikten stilde ayırt edilemedi (−0,30, p = 0,19). Melodi ve kalitede biraz geride (−0,55 / −0,60, p ≈ 0,04 düzeltmesiz).
- Nesnel ölçümler bozulmayı görmedi. CLAP stil doğruluğu gerçek müzikte bile %27,5 kaldı, kosinüsler hep ≈ 0,99; bu ayarda CLAP ayırt edici değil.

**İnceleme (kuralın istediği gibi; kayıp eğrisi ve ayarlar):**
- Kayıp 1. epoch'ta 1,04'ten 10. epoch'ta 0,72'ye indi, sonra düzleşti (100. epoch 0,69). Son 90 epoch kaybı neredeyse hiç düşürmedi ama ağırlıklar değişmeye devam etti: aşırı eğitim için güçlü bir aday. Rank 64, lr 1e-4, 200 parçada 5.000 adım.
- Kurulum uyumsuzluğu: Side-Step'in kendi belgesi (`docs/sidestep/Model Management.md`) turbonun damıtılmış olduğunu, CFG ile eğitilmediğini ve kesikli 8 adımlı takvim kullandığını söylüyor. Ayrıca "turbo için asıl kesikli takvim uygundur" diyor. "fixed" modu ise sürekli zaman adımı ve CFG bırakma kullanıyor, yani base/SFT modellerine göre. Yukarıdaki "resmî önerilen" ifadesi turbo için doğru değildi. Damıtılmış 8 adımlı davranışın bozulması dinlenen kusurlarla uyumlu.
- Ayarlar değişecekse ön kayıt kuralı gereği yeni bir ön kayıt yazılacak.

**Tanı testi (keşif amaçlı, karara katılmaz, 22 Kasım 2026):**
- **Amaç:** Bozulmanın sebebi aşırı eğitim mi, eğitim modu mu? Bunu ayırmak.
- **Kesitler:** Her stilin ilk istemi (`*_01`) için 10 kesit, iki çeşitte: `kesitler/tani_ep20` (20. epoch adaptörü, tam güç) ve `kesitler/tani_yarim` (son adaptör, yarım güç).
- **Kör sayfa:** Bu iki çeşit ace_sifir ve ace_lora ile birlikte 10 grup × 4 kesit olarak dinleniyor; sorular kalite ve stil. Sayfa `dinleme/tani/sayfa`, cevap anahtarı `dinleme/tani/cevap_anahtari.json`, üreten betik `kod/tani_sayfa.py`.
- **Teknik not:** ACE-Step adaptör adını klasör adından alıyor ve noktaya izin vermiyor. Bu yüzden 20. epoch adaptörü `lora/epoch20/` klasörüne kopyalandı.
- **Kayıt hatası:** Dinleme sunucusu "id,kalite,stil" başlığını tanımıyordu, ilk kayıtlar reddedildi. Başlık eklendi; puanlar tarayıcıdan yeniden gönderildi, hiçbiri kaybolmadı.
- **Sonuç** (zeynep, 10 grup; kaynak `dinleme/tani/sonuc_zeynep.json`):

  | Çeşit | Kalite | Stil | ace_sifir'e göre kalite |
  |---|---|---|---|
  | ace_sifir | 4,0 | 4,1 | — |
  | ace_lora (son, tam güç) | 2,7 | 2,7 | −1,3 (8/10 düşük, p = 0,03) |
  | tani_ep20 (20. epoch, tam güç) | 2,5 | 2,4 | −1,5 (8/10 düşük, p = 0,008) |
  | **tani_yarim (son, yarım güç)** | **4,7** | **4,7** | +0,7 (5 yüksek / 2 düşük, p = 0,17) |

- **Yorum:**
  - Bozulma 20. epoch'ta zaten var, yani sebep epoch sayısı değil. Adaptör tam güçte fazla güçlü; yarım güçte bozulma kayboluyor ve puan ince ayarsız modelden bile biraz yüksek. Bu fark anlamlı değil.
  - Tam gücün fazla olması rank 64, alpha 128 (ölçek 2) ve lr 1e-4 ayarlarıyla, ayrıca turbo için uygun olmayan "fixed" moduyla uyumlu.
  - Ana testle tutarlılık iyi: aynı kesitlerde ace_sifir 4,0, ace_lora 2,7 çıktı (ana testte 4,15 ve 2,45).
  - Kalite ve stil puanları neredeyse her kesitte aynı. İki soru ayrı şeyler ölçmüyor olabilir.
- **Sınırlar:** Tek dinleyici, 10 kesit. Bu istemler ana testte de dinlenmişti. Keşif amaçlı bir sonuç, doğrulanması gerekiyor.
