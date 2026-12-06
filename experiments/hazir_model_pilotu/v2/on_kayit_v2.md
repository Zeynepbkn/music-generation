# Ön kayıt: LoRA v2 (hazır model pilotu, 2. tur)

22 Kasım 2026'da, v2'ye ait hiçbir eğitim, ses ya da ölçüm yokken yazıldı. Özeti (SHA-256) `v2/uretim_v2.log` dosyasının ilk satırına yazılır.

## Gerekçe

Pilotun kararı **Bozulma** oldu (`../README.md`, Sonuç bölümü). Keşif amaçlı tanı testinde iki bulgu çıktı:

- 20. epoch adaptörü tam güçte bozuktu: kalite 2,5, ince ayarsız model 4,0. Demek ki sebep epoch sayısı değil.
- Son adaptör yarım güçte iyiydi: kalite 4,7.

Buradan çıkan hipotez: **adaptör fazla güçlü.** v2'de bu yüzden üç şey değişiyor:

1. Adaptörün öğrendiği değişiklik yarıya iniyor: alpha = rank.
2. Eğitim, validation kaybına göre erken durduruluyor.
3. Aday adaptörler önce otomatik ölçüyle eleniyor; yalnızca en iyi 2 aday kör dinlemeye giriyor.

Test seti kullanılmaz.

## 1. Eğitim

- **Veri:** Pilotla aynı 200 train parçası (`lora_tensor/`), değişiklik yok.
- **Ayarlar:** Side-Step "fixed" modu, turbo. rank 64, **alpha 64** (pilotta 128), dropout 0,1, lr 1e-4, batch 1, gradyan biriktirme 4, warmup 100, cosine (100 epoch üzerinden), CFG bırakma 0,15, seed 42, gradyan checkpointing.
- **Checkpoint:** Her 5 epoch'ta bir.
- **Validation kaybı verisi:** Validation setinden her stilden 3, toplam 30 parça. Parçalar `random.Random(31)` ile, pilot istemlerinin dışından seçilir. Her parçanın ortasından 60 saniye alınır, ön işleme eğitim verisiyle aynıdır.
- **Validation kaybı hesabı:**
  - Her parça için 4 sabit gürültü ve zaman adımı çekilir (seed 1234). CFG bırakma kapalıdır, gradyan hesaplanmaz.
  - Kayıp eğitim kaybıyla aynı formülle hesaplanır (akış eşleştirme MSE).
  - 0. epoch'ta (adaptör sıfırken, yani ince ayarsız model) ve her checkpoint'te ölçülür.
- **Erken durdurma:**
  - En iyi validation kaybı arka arkaya 3 ölçümde (15 epoch) iyileşmezse eğitim durur. Hiç durmazsa 100. epoch'ta biter.
  - b = validation kaybının en düşük olduğu epoch. b = 0 çıkarsa b = 5 alınır.

## 2. Adaylar ve otomatik eleme (dinleme yok)

- **Checkpoint'ler:** {r(b/4), r(b/2), b, b+5, b+10} kümesi. r, en yakın 5'in katına yuvarlamadır ve en az 5'tir. Kaydedilmiş olmayanlar atlanır, tekrar edenler bir kez sayılır.
- **Güçler:** {0,25, 0,5, 0,75, 1,0}. En fazla 5 × 4 = 20 aday çıkar. Karşılaştırma için ince ayarsız model (ace_sifir) de aynı istemlerle üretilir.
- **Sıralama istemleri:** Validation setinden her stilden 4, toplam 40 parça. Parçalar `random.Random(32)` ile, pilot istemlerinin ve validation kaybı parçalarının dışından seçilir.
  - Her istem için metin, pilottaki gibi parçanın etiketlerinden kurulur.
  - seed = 2000 + istem sırası. 30 saniye üretilir, 5–25 saniye arası kesilir.
- **Kalite ölçüsü PQ:** Audiobox Aesthetics "production quality" puanı (1–10), 40 kesitin ortalaması.
- **Verimize yakınlık ölçüsü KAD:**
  - Kernel Audio Distance: yansız MMD², RBF çekirdek, ×1000. Düşük değer gerçek müziğimize daha yakın demektir.
  - Gömmeler CLAP (`laion/larger_clap_music`) ile hesaplanır, 10 saniyelik pencereler kullanılır; her kesitten 2 pencere çıkar.
  - Referans: pilot istemleri ve sıralama istemleri dışındaki bütün validation parçalarının ortadaki 20 saniyesi.
  - Çekirdek genişliği σ, referans pencereleri arasındaki uzaklıkların medyanıdır.
- **Ezberleme kontrolü (E1):** Pilottaki kuralın aynısı.
  - Ölçü: Bir kesitin CLAP penceresiyle LoRA eğitim pencereleri arasındaki en yüksek kosinüs.
  - Eşik: Bütün validation parçalarında aynı değerin 99. yüzdeliği.
  - Kural: 40 kesitin %20'sinden fazlası (≥ 9) eşiği geçen aday elenir.
- **Ölçü kontrolü (kulakla uyum; mevcut puanlarla yapılır, yeni dinleme yok):**
  - **S1 (PQ):** PQ ortalamaları, sizin puanladığınız iki çiftte kulağınızla aynı yönde olmalı: ace_sifir > ace_lora (ana test, 40'ar kesit) ve tani_yarim > tani_ep20 (tanı testi, 10'ar kesit).
  - **S2 (KAD):** Pilotun 40 istemiyle KAD(ace_sifir) < KAD(sifirdan) ve KAD(ace_sifir) < KAD(ace_lora) olmalı.
  - **Raporlanan (karar dışı):** Ana testte puanlanan 80 kesitte PQ ile kalite puanı arasındaki Spearman korelasyonu.
- **Seçim:**
  - **Uygun aday:** E1'i geçen ve PQ ≥ PQ(ace_sifir) − 0,25 olan aday. Uygun adaylar KAD'a göre küçükten büyüğe sıralanır, ilk 2 aday son dinlemeye girer.
  - **S1 geçmezse:** PQ koşulu uygulanmaz, sıralama yalnızca KAD'la yapılır.
  - **S2 geçmezse:** Uygun adaylar PQ'ya göre büyükten küçüğe sıralanır.
  - **İkisi de geçmezse:** b checkpoint'i 0,5 ve 1,0 gücüyle seçilir.
  - **Dinlemesiz kapanış:** S2 geçmişken hiçbir uygun adayın KAD'ı ace_sifir'den düşük değilse dinleme yapılmaz. Karar "**LoRA v2 verimize ölçülebilir bir yakınlaşma sağlamadı**" olur. Hiç uygun aday kalmazsa karar "**v2 bozulma**" olur.

## 3. Son kör dinleme (karar burada)

- **Gruplar:** 20 grup. Pilot istemlerinden hiç dinlenmemiş olanlar kullanılır: her stilin 3. ve 4. istemi (`*_03`, `*_04`).
- **Kesitler:** Her grupta gercek, ace_sifir (pilotun mevcut kesitleri, aynı seed = 1000 + istem sırası), aday 1 ve aday 2. Tek uygun aday kalırsa grupta 3 kesit olur.
- **Sunum:** Sıralar ve harfler `random.Random(13)` ile karıştırılır. 44,1 kHz mono, −20 LUFS.
- **Sorular:** Kalite ve stil, 1–5 puan, pilottaki tanımlarla.
- **Ana testler:**
  - B1 = aday 1 − ace_sifir, B2 = aday 2 − ace_sifir; ikisi de stil puanında.
  - Grup bazında iki yönlü Wilcoxon, Holm düzeltmesi (2 test), α = 0,05.
- **Koruma (K):** Adayın kalite ortalaması − ace_sifir ≥ −0,5.
- **16'dan az tam grup varsa analiz yapılmaz.**

| Durum | Karar |
|---|---|
| En az bir adayın B testi anlamlı ve pozitif, K geçiyor | **Uyarlanıyor.** Bu adaylardan stil ortalaması yüksek olan seçilir. Tam eğitim yapılır: 3.001 train parçası, aynı ayarlar ve aynı erken durdurma, seçilen güç |
| B anlamlı değil, ama K'yi geçen bir adayın stil ortalaması ≥ ace_sifir | **Fark gösterilemedi.** Aynı ayarla tam veride tek bir deneme yapılır, aynı protokolle değerlendirilir. 2. yolda arayüze ace_sifir girer |
| Diğer bütün durumlar | **LoRA bu kurulumla bırakılır.** Arayüze ace_sifir girer; Stable Audio 3 B bölümü denenir |

Hiçbir dinleme kesiti, dinleyerek ya da ölçüme bakarak değiştirilmez veya yeniden üretilmez. Teknik bir hata olursa (sessiz dosya, NaN, yarıda kesilme) kesit yeniden üretilir ve log'a yazılır.
