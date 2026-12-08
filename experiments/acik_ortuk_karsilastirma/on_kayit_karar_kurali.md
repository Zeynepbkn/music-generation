# Ön kayıt (TASLAK): Açık zincir ile örtük hizalamanın test setinde karşılaştırılması

**Durum:** 6 Aralık 2026.
- **§2 (v2b eğitimi) kullanıcı tarafından onaylandı; eğitim bu sürümle başlıyor.** SHA-256 özeti her sürecin başında
  `uretim.log`'a yazılır.
- §3–§8, eğitim sürerken kullanıcıyla kesinleştirilir. Test seti işlemleri ve dinleme bu kesinleşmeden önce başlamaz.
- Bu sürümden sonraki her değişiklik §9'a tarih ve gerekçeyle yazılır.

## 0. Amaç ve ana soru

3.001 parçalık (202,6 saat) veriyle sıfırdan eğitilen sistemde melodi duyulmadı. Hibrit v2 dinlemesinde melodi 5
üzerinden 1,70 aldı, gerçek müzik 4,85 aldı.

**Ana soru:** Az veride nota bilgisini modele vermenin iki yolu var: üretimde açıkça (zincir) ve eğitimde içeriden
(örtük hizalama, MIDI-REPA). Hangisi daha iyi melodi veriyor?

| | Soru |
|---|---|
| **AS1** | Doğru notalar üretimde açıkça verildiğinde, sesleştirici örtük hizalamadan (v2b) daha iyi melodi üretir mi? Açık yolun üst sınırı. |
| **AS2** | Notaları da model yazdığında, tam zincir (besteci → sesleştirici) örtük hizalamadan (v2b) daha iyi melodi üretir mi? |

Bu deney, ilk deneylerin (hibrit v2, 2 Aralık; Aşama 1, 4 Aralık; Aşama 2, 6 Aralık) bulunan sorunları düzeltilmiş
**doğrulama tekrarıdır**. İlk deneylerin sonuçları değişmez ve makalede ayrıca raporlanır.

**İlk deneylerde bulunan ve burada düzeltilen sorunlar:**

| Sorun | Düzeltme |
|---|---|
| Hibrit v2'nin REPA hedefi zaman kaymalı rulolarla eğitildi (rulo sesin ~%0,7 gerisinde, parça ilerledikçe büyüyen kayma) | v2b: düzeltilmiş rulolarla yeniden eğitim (§2) |
| Aşama 1'de gerçek kesit, sesleştiricinin seslendirdiği parçanın aynı 20 sn'siydi (körleme bozuk) | Gerçek referans başka bir parçadan (§4) |
| Aşama 1'deki hibrit v2 ve sıfırdan kesitleri v2 dinlemesindekilerin birebir aynısıydı (aynı seed) | Yeni seed'ler, yeni parçalar (test seti) (§4) |
| Aynı kesitler farklı sayfalarda farklı puan aldı (v2: 2,55 → 2,20) | Bütün sistemler tek sayfada (§4) |
| "Melodi" sorusu tanımsızdı; üç soruya çoğunlukla aynı puan verildi (v2: 80 kesitin 77'si) | Tanımlı ölçek; önce yalnızca melodi sorulur (§4) |

## 1. Sistemler

| Kısa ad | Sistem | Checkpoint | Durum |
|---|---|---|---|
| `v2b` | Hibrit v2, düzeltilmiş rulolarla | `acik_ortuk_karsilastirma/checkpoints/best.pt` | Yeni eğitim (§2) |
| `seslestirici` | Nota koşullu sesleştirici, **test parçasının gerçek notalarıyla** | `iki_asamali_zincir/asama1_seslestirici/checkpoints/best.pt` | Donmuş |
| `zincir` | Besteci → sesleştirici (yalnızca stil) | `iki_asamali_zincir/asama2_besteci/checkpoints/best.pt` + sesleştirici | Donmuş |
| `sifirdan` | En iyi sıfırdan sistem (yalnızca stil) | `models/sifirdan_en_iyi_2026-11-19/` | Donmuş; yalnızca raporlanır |
| `gercek` | Test setinden gerçek kayıt (orta 20 sn) | — | Üst sınır referansı |

Yalnızca nesnel ölçümlerde ayrıca: `v2` (eski hibrit v2; rulo düzeltmesinin etkisi için) ve `vae_tavan` (test
parçasının ACE VAE'den geçirilmiş hâli; nota takibinin tavanı).

**Örnekleme ayarları, bütün DiT sistemleri için aynı (değişmez):** 50 adım Euler, CFG 3,0, 30 sn pencere, 5–25 sn
tutulur, 48 kHz mono. Sıfırdan sistem kendi dondurulmuş ayarıyla (CFG 3, sıcaklık 1,0, top-k 250) üretir.

## 2. v2b eğitimi: yayımlanmış MIDI-REPA tarifi (kullanıcı kararı, 6 Aralık 2026)

**Gerekçe:** Makale örtük hizalamayı MIDI-REPA (Yu, Tsai, Yang, arXiv 2610.20967) ile karşılaştırdığını söyleyecek. İlk
hibrit v2 bu tariften farklıydı (BCE, yumuşak hedef, MLP başlık). v2b yayımlanmış tarifi izler. İlk v2 "ilk deney"
olarak raporlanır.

**hibrit_v2'ye göre değişenler (hepsi `kod_farki.txt`'de):**

| | hibrit v2 | v2b (MIDI-REPA tarifi) |
|---|---|---|
| Nota rulosu | `basic_pitch_roll_25fps` (zaman kaymalı) | `basic_pitch_roll_25fps_v2` (zamanı düzeltilmiş; Aşama 1 ve 2 ile aynı) |
| Hedef | Yumuşak rulo [0, 1] | İkili rulo: yumuşak rulo > 0,3 (Basic Pitch'in kare eşiği, projenin nota ölçümleriyle aynı) |
| Kayıp | BCE | Notası olan karelerde, projeksiyon ile ikili rulo arasındaki kosinüs benzerliğinin negatif ortalaması (karede nota yoksa o kare sayılmaz) |
| Projektör | 2 katmanlı MLP | Tek katmanlı zamansal evrişim, Conv1d(768 → 88, çekirdek 3). MIDI-REPA çekirdek boyunu vermiyor; 3 bizim seçimimiz |
| Katman | 4. blok sonrası (16 bloktan) | Aynı: 4. blok sonrası = derinliğin %25'i. MIDI-REPA'nın seçtiği L2, 12 bloğun 3.'sü = %25 |
| Ağırlık λ | 0,5 | 0,5 (MIDI-REPA ile aynı) |
| Zaman aralığı | Bütün t | Bütün t (MIDI-REPA'nın seçtiği [0, 1]) |
| Parametre | 120,7M | 120,2M (projektör daha küçük) |

**Değişmeyenler (`hibrit_v2_repa/config.yaml` ile birebir):**
- model 768 × 16, QK-norm;
- stil bırakma %15;
- lr 1e-4, 5.000 adım ısınma, kosinüsle 1e-5'e, EMA 0,9995;
- batch 16, 30 sn pencereler, stil ve sanatçı dengeli örnekleme, seed 0;
- adım sayısı: **140.969, hibrit v2 ile aynı** (§9'daki değişiklik; 24 saat kuralı yerine);
- her 4.000 adımda validation, sabır 10;
- çökme koruması ve 2. saat kısa deneme kapısı.

**Diğer:** Rastgele başlangıç. Train verisi aynı 3.001 parça. Nota çıkarıcı Basic Pitch; MIDI-REPA'da da denenmiş ve
zincirle aynı notaları kullanmak için gerekli.

**Kod testi (6 Aralık 2026):** 20 adım, eğitim ve validation çalıştı. val_repa 0,0038 → 0,0025, beklenen yönde
(rastgele başlangıçta kosinüs ≈ 0, öğrendikçe −1'e iner).

**Checkpoint seçimi:** v2 ile aynı; validation setinde en düşük val_flow (EMA). Test seti seçimde kullanılmaz.

## 3. Test setinin kullanımı

- **Gerekçe:** Test seti 5 Kasım 2026'dan beri mühürlü ve "bir kez, son değerlendirme için" saklanıyor. Şimdiye kadar
  hiçbir model seçiminde, ölçümde ya da dinlemede kullanılmadı.
- **Kapsam:** Test seti yalnızca okunur, içeriği değişmez. `data/manifests/sealed/` dokunulmaz.
- **Hazırlık:** Test parçalarının nota ruloları, Aşama 1'in `nota_rulosu.py` koduyla, train ve validation ile aynı
  ayarlarla çıkarılır → `data/cache/basic_pitch_roll_25fps_v2/test/`. VAE tavanı için gereken test gizilleri de aynı
  yolla çıkarılır.
- **Model seçimine giremez:** Test setinden çıkan hiçbir sayı checkpoint seçimine, örnekleme ayarına ya da başka bir
  karara giremez. v2b'nin checkpoint'i validation setiyle seçilir (v2 ile aynı kural).

## 4. Kör dinleme (karar bu dinlemeden çıkar)

**Gruplar:** 30 grup, stil başına 3.
- Her grup için test setinden `random.Random(97)` ile iki farklı parça seçilir:
  - **nota kaynağı:** sesleştiriciye notaları verilen parça;
  - **gerçek referans:** sayfada `gercek` olarak çalınan parça.
- İki parça aynı stilden, farklı parçalardır; mümkünse farklı sanatçılardandır.
- Bütün parçalarda **orta pencere** kullanılır: orta 30 sn'nin 5–25 sn'si, eski dinlemelerle aynı kural.

**Kesitler (grup başına 5):** `gercek`, `seslestirici`, `zincir`, `v2b`, `sifirdan`.
- Grup n'deki bütün üretilen kesitler **seed 300 + n** ve grubun stiliyle üretilir.
- Bu seed'ler daha önce hiçbir dinlemede kullanılmadı (eski dinlemeler 100 + n ve 200 + n).

**Sayfa:**
- Grup sırası ve harfler (V W X Y Z) `random.Random(101)` ile karıştırılır.
- 44,1 kHz mono, −20 LUFS (eski sayfa koduyla aynı).
- Sayfa iki oturuma bölünür (15'er grup). Puanlar otomatik kaydedilir.
- **Her grupta önce yalnızca melodi sorulur** (5 kesitin hepsi), sonra ses kalitesi. Stil sorulmaz (§9).
- **Ölçekler (1–5, sayfada yazılı):**
  - **Melodi:** 1 = takip edilebilir melodi yok · 2 = arada kısa melodi parçaları · 3 = melodi parçaları var ama dağınık
    · 4 = çoğunlukla takip edilebilir melodi · 5 = tutarlı, takip edilebilir melodi.
  - **Ses kalitesi:** 1 = çok bozuk/gürültülü · 3 = belirgin kusurlar var · 5 = temiz, kusursuz.
- Dinleyici: zeynep (tek dinleyici).

## 5. Hipotezler ve karar kuralı

- **H1 (AS1):** `seslestirici − v2b`, melodi.
- **H2 (AS2):** `zincir − v2b`, melodi.
- **Test:** Grup başına puan farkı, iki yönlü Wilcoxon işaretli sıralar testi. Farkı 0 olan gruplar testten düşer
  (scipy varsayılanı). İki hipotez üzerinde Holm düzeltmesi, α = 0,05.
- **En az 24 tam grup** gerekir (30'un %80'i); daha azsa karar verilmez.
- **Her hipotez için üç sonuç, önceden tanımlı:**

| Sonuç | Şart | Anlamı |
|---|---|---|
| Açık yol daha iyi | Holm p < 0,05 ve ortalama fark ≥ +0,5 | Bu koşullarda açık yol daha iyi melodi veriyor |
| Örtük hizalama daha iyi | Holm p < 0,05 ve ortalama fark ≤ −0,5 | Bu koşullarda örtük hizalama daha iyi melodi veriyor |
| Fark gösterilemedi | Diğer bütün durumlar | "Fark yok" denmez; yalnızca "gösterilemedi" |

- **+0,5 eşiği:** Bütün eski ön kayıtlarla aynı; ölçeğin yarım basamağı, pratik olarak duyulabilir en küçük fark.

**Yalnızca raporlanacaklar (karara girmez):** `zincir − sifirdan`, `v2b − sifirdan`, `seslestirici − zincir`; kalite
puanları; her sistemin `gercek`'e uzaklığı. Bunlarda Holm uygulanmaz; p değerleri "keşif amaçlı" diye
yazılır.

**Analiz:** `kod/analiz.py --listener zeynep`, eski analizlerle aynı yapı. Ayrıca (raporlanır, karara girmez):
- her fark için %95 bootstrap güven aralığı (gruplar üzerinden, 10.000 yeniden örnekleme, seed 0);
- dinleyici bilgileri: müzik eğitimi, dinleme düzeni (kulaklık modeli), oturum tarihleri ve süreleri.

## 6. Nesnel ölçümler (test setinde; yalnızca raporlanır)

**Sıra:** Nesnel ölçümler, dinleme puanları teslim edildikten **sonra** hesaplanır. Böylece dinleyici sayılardan
etkilenmez.

**Ölçüm seti:**
- Test setinin 297 parçasının her biri için, her sistemden bir kesit: parçanın stili, seed 5000 + parça sırası.
- `seslestirici` her parçanın kendi notalarıyla üretilir.
- Referans (`gercek`): 297 parçanın orta 20 sn'si. FAD ve KAD için tabanı, referansın A ve B yarılarının birbirine
  uzaklığı verir.

| Ölçüm | Ne ölçer | Literatürde kim kullanıyor | Uygulama |
|---|---|---|---|
| **FAD-VGGish** | Üretilen ve gerçek ses dağılımlarının uzaklığı | MusicGen, AudioLDM, MusicLDM, Music ControlNet | VGGish gömmeleri, 297'ye 297 kesit. **Kütüphane kurulacak** |
| **FAD-CLAP** | Aynı soru, müziğe özel gömme | ATTM 2026 yarışması, MIDI-REPA | Resmî LAION-CLAP müzik checkpoint'i (eski ölçümlerle aynı) |
| **KAD** | FAD'ın az örnekte yansız alternatifi | Chung ve ark. 2025 | Eski ölçümlerle aynı tanım |
| **KL-PaSST** | AudioSet etiket dağılımının gerçeğe benzerliği | MusicGen, AudioLDM | Stilin gerçek ortalamasına KL |
| **CLAP stil skoru ve doğruluğu** | Stile uyum | MusicGen, Stable Audio (metin uyumu olarak) | "<stil> music" metnine kosinüs; 10 stil arası doğruluk |
| **Audiobox Aesthetics** (PQ, PC, CE, CU) | Kalite, karmaşıklık, keyif, kullanışlılık | Tjandra ve ark. 2025; AudioMOS 2025 | Dördü de |
| **Nota F1 (başlangıç, 50 ms)** | Notaların doğru seslendirilmesi | Hawthorne ve ark. 2022; Maman ve ark. 2025 | `mir_eval.transcription`, yalnızca başlangıç. **Kütüphane kurulacak.** `seslestirici`, `zincir` (bestecinin rulosuna karşı), `vae_tavan` |
| **Kare F1** | Aynı soru, kare düzeyinde | Projenin önceki ölçümü | Eşik 0,3 (eski ölçümle aynı) |
| **Kroma melodi doğruluğu** | En baskın perde sınıfının kare kare tutması | Music ControlNet | 12 perde sınıfına katlanmış rulolarda en baskın sınıfın eşleşme oranı |
| **Sembolik melodi istatistikleri** | Yalnızca stilden üreten sistemler dahil, ürettiği notaların gerçek müziğe benzerliği | Yang ve Lerch 2020 (Neural Computing and Applications) | Transkripsiyondan perde sınıfı entropisi, perde aralığı, çok seslilik, nota yoğunluğu; gerçek test dağılımıyla örtüşme alanı (OA) |
| **E1 ezberleme** | Train setini kopyalama | Proje kuralı | Eski tanım; yalnızca raporlanır |

**Ölçülen sistemler:** gercek (taban), vae_tavan, seslestirici, zincir, v2b, v2 (eski), sifirdan.

## 7. Adımlar

1. Ön kaydın onayı ve SHA-256 özeti.
2. Test setinin nota rulosu ve gizilleri (§3).
3. v2b: hız testi, 140.969 adım eğitim (§2, §9).
4. Dinleme kesitleri ve sayfa (§4). Port 8611.
5. Kullanıcı dinlemesi (iki oturum).
6. Analiz (§5).
7. Nesnel ölçümler (§6).
8. `docs/makale_deneyler.md`'ye yeni bölüm; makale metni.

## 8. Önceden bilinen sınırlılıklar (makalede yazılır)

- **Tek dinleyici, aynı zamanda araştırmacı.** Hipotezleri ve ilk sonuçları biliyor. Hafifletenler: körleme, karışık
  sıra, önceden yazılmış karar kuralı.
- **Her sistem bir kez eğitildi;** eğitim tohumu varyansı ölçülmedi.
- **Sıfırdan sistem ayırt edilebilir:** 22,05 kHz, farklı tını. Yalnızca raporlanıyor.
- **Hazır bileşenler:** Ses VAE'si (ACE-Step 1.5) ve nota etiketleyicisi (Basic Pitch) önceden eğitilmiş ve donmuş.
- **Kalan sistem farkları:**
  - koşul bırakma oranları (iki koşul olduğu için zorunlu uyarlama);
  - zincirin iki modelden oluşması (kapasite ve eğitim süresi zincirin lehine);
  - AS1'de sesleştiriciye gerçek notaların verilmesi (sorunun tanımı).
- **Notalar miks kayıt transkripsiyonu,** temiz MIDI değil.
- **Zincirde exposure bias (maruz kalma yanlılığı):** Sesleştirici yalnızca gerçek rulolarla eğitildi; üretimde
  bestecinin kusurlu rulolarını alıyor. Literatürdeki çare, seslendiriciyi kusurlu planlarla da eğitmek (Dai ve ark.,
  2026; Li ve ark., 2026; özet: Modrzejewski ve ark., arXiv 2610.38252, §25–26). Uygulanmadı; gelecek çalışma. Piyano
  kontrolü bestecinin notalarının seslendirilmeden önce de zayıf olduğunu gösteriyor (2,40'a karşı 4,00), yani zincirin
  geride kalmasının tek açıklaması bu değil.
- **MIDI-REPA'nın nota çıkarıcısı:** Yayımlanmış en iyi sonuç MuScriptor ile. Biz Basic Pitch kullanıyoruz (MIDI-REPA'da
  da denenmiş), çünkü iki yol aynı notalarla beslenmeli.
- **Veri boyutu:** MIDI-REPA ~3.161 saatle eğitildi; bizim veri 202,6 saat (~1/15'i).
- **Kısa deneme kapısının PQ eşiği erken adımlarda ayırt edici değildi.** Kapı 10 kesitle "PQ ≥ gürültü tabanı + 0,5"
  koşulunu arıyordu. v2 16.000. adımda bu eşiği 0,027 farkla geçti; v2b 12.000. adımda 0,115 farkla kaldı (iki sonuç
  da eşiğin dibinde). 12.000–16.000 adımdaki bir modelin ses kalitesi, eğitim sonundaki kalitesini göstermiyor ve 10
  kesitlik ölçüm gürültülü. Bu yüzden v2b'de kapı yalnızca kaydedildi, eğitimi durdurmadı (§9). Kapının sağlık
  kontrolü kısmı (sessiz/NaN kesit yok, kayıp düşüyor) geçerli kaldı. Sistemler kapı sonucuyla değil, eğitim
  bittikten sonraki dinleme (§5) ve test seti ölçümleriyle (§6) karşılaştırılıyor.

## 9. Değişiklik kaydı

- **6 Aralık 2026 20:11, adım sayısı (kullanıcı kararı).**
  - İlk başlatmada hız testi 0,674 sn/adım ölçtü (v2: 0,613). GPU masaüstü uygulamaları ve açık arayüzle
    paylaşılıyordu. 24 saat kuralı 128.171 adım verdi; v2 140.969, sesleştirici 142.248 adım almıştı.
  - Eğitim 0. adımın validation'ından hemen sonra elle durduruldu, dosyaları silindi.
  - Karar: v2b **140.969 adım**, v2 ile aynı sayıda güncelleme ve aynı öğrenme hızı eğrisi. Bu hızla yaklaşık 26,4
    saat sürer. `hiz_testi.json`'da ölçülen değerler korunur; `max_steps` alanı 140.969 yapıldı,
    `max_steps_from_budget` 128.171 olarak saklandı.
  - Gerekçe: Sistemler arasındaki farkın eğitim miktarından gelmemesi. Sesleştiriciden fark %0,9.
- **6 Aralık 2026, dinlemede stil sorusu kaldırıldı (kullanıcı kararı; dinleme başlamadan, hiçbir kesit üretilmeden).**
  - Gerekçe: Önceki dinlemelerde stil puanı melodi puanını tekrarladı (hibrit v2: 80 kesitin 77'sinde üç soruya aynı
    puan). Stil zaten karara girmiyordu. Stil uyumu nesnel olarak ölçülmeye devam ediyor (§6, CLAP stil skoru ve
    doğruluğu, 297 kesit). Dinleme kısalıyor.
  - Sayfa her grupta önce melodiyi, sonra ses kalitesini sorar. Ana hipotezler (§5) değişmez.
- **6 Aralık 2026, kısa deneme kapısı v2'nin sınandığı adıma eşitlendi (kullanıcı kararı; yeniden başlatma 23:14).**
  - Olan: Kapı "2. saatten sonraki ilk doğrulamada" çalışıyor. v2b 12.000. adımda 2,06 saate ulaştığı için kapıya
    12.000. adımda girdi ve PQ 5,813 ile kaldı (eşik 5,928; gürültü tabanı 5,428 + 0,5; sessiz/NaN 0/10).
    v2 ise 12.000. adımda 2,00 saatin altında kaldığı için 16.000. adımda sınanmıştı (PQ 5,955, geçti).
  - Değişiklik: Eğitim `last.pt`'den (12.000. adım) devam ediyor; kapı yeniden, v2 ile aynı adımda (16.000)
    çalışıyor (`egit.py --kapi-adimi 16000`). Kapının kuralı ve eşiği değişmedi. 16.000'de de kalırsa karar
    "kısa denemede başarısız" olur ve tekrar denenmez.
  - Gerekçe: İki sistemin aynı eğitim miktarında sınanması. 12.000. adımdaki kapı çıktısı `kisa_kapi_adim12000/`
    klasöründe saklandı.
- **6 Aralık 2026, kısa deneme kapısı artık eğitimi durdurmuyor (kullanıcı kararı, kapı sonucu görülmeden önce).**
  - Değişiklik: 16.000. adımdaki kapı çalışır ve sonucu kaydedilir (`kisa_kapi/sonuc.json`, `uretim.log`), ama
    sonuç ne olursa olsun eğitim 140.969 adıma kadar sürer (`egit.py --kapi-durdurmaz`). Yukarıdaki maddedeki
    "16.000'de de kalırsa karar 'kısa denemede başarısız' olur" hükmü bununla kaldırıldı.
  - Gerekçe (kullanıcı): Önceki sistemlerde ses kalitesi ilerleyen adımlarda artmaya devam etti (v2: 12.000. adımda
    val_flow 1,394, 16.000'de 1,321). Kapı yalnızca erken bir sağlık kontrolüydü; eğitimi bitmiş sistemlerin
    karşılaştırması §5'teki dinlemeyle yapılıyor.
  - Makalede: v2b'nin kısa deneme kapısı sonuçları (12.000 ve 16.000) olduğu gibi raporlanacak. Kapıda kalırsa
    bu, sistemin v2'den farklı bir yoldan geldiğini gösteren bir bulgu olarak yazılacak.
  - Yeniden başlatma, 12.000. adımdaki `last.pt`'den yapıldı; 12.000–12.500 arası yaklaşık 5 dakikalık eğitim atıldı.
- **8 Aralık 2026, CLAP stil skoru ve stil doğruluğu makalede raporlanmıyor (kullanıcı kararı; sonuçlar görüldükten sonra).**
  - Olan: §6'daki ölçüm listesinde yer alan iki stil ölçüsü hesaplandı (`olcumler/olcum.json`,
    `olcumler/olcum_tablosu.md`) ve dosyalarda duruyor, ama makalenin tablolarından çıkarıldı.
  - Gerekçe (kullanıcı): Dinlemede yalnızca melodi ve ses kalitesi puanlandı; melodi kopuk ya da bozuk olunca stil
    zaten anlaşılmıyordu. Ayrıca CLAP'in sıfır atışlı stil tahmini gerçek kesitlerde bile 0,25 doğrulukta kaldı.
  - Bu iki ölçü hiçbir karara girmiyordu (§5); karar kuralları değişmedi.
