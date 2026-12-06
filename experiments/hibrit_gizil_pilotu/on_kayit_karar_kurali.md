# Ön kayıt: hibrit pilot, hazır ses sıkıştırıcı + sıfırdan eğitilen üretici

**Yazıldığı an:** 24 Kasım 2026. Bu pilota ait hiçbir kod, ölçüm ya da eğitim yokken yazıldı. LoRA v3 eğitimi o sırada sürüyordu; bu pilot onun hiçbir dosyasını kullanmaz ve değiştirmez.

**Kanıt:** Bu dosyanın SHA-256 özeti, pilotun ilk betiği çalışınca `uretim.log` dosyasının ilk satırına yazılır. Sonradan tek bir harf değişirse özet tutmaz.

**Durum: taslak.** §2'deki hız testi ve §3'teki ilk kontrol yapılmadan ve kullanıcı onayı alınmadan hiçbir adım başlamaz. Hız testi yalnızca bu ön kayıtta "ölçülecek" diye bırakılan sayıları doldurur. Kuralları değiştirmez.

## 0. Bu pilot hangi yola ait?

- **Projenin iki yolu (16 Kasım 2026):**
  1. Hiç hazır bileşen içermeyen sıfırdan sistem.
  2. Hazır bir modelin ince ayarı.
- **Bu pilot ikisi de değil.**
  - Hazır olan: ACE-Step 1.5'in ses sıkıştırıcısı (VAE). Dondurulur, hiç eğitilmez.
  - Sıfırdan olan: Besteleyen model (üretici). Hiçbir hazır ağırlık kullanmaz ve yalnızca bizim train verimizle eğitilir.
  - Bu yüzden adı **hibrit yol**.
- **Makalede:** Sıfırdan sistemle aynı tabloya konmaz, ayrı bir satır olarak raporlanır.
- **Kullanıcının kararı:** Bunun 1. yolun yerine mi geçeceği, yoksa üçüncü bir yol mu olacağı kullanıcıya aittir.

## 1. Soru ve gerekçe

**Soru:** Dondurulmuş ACE-Step VAE'sinin gizil uzayında, bizim verimizle sıfırdan eğitilen bir flow matching üreticisi, mevcut en iyi sıfırdan sistemimizden daha iyi müzik üretir mi?

- **Mevcut en iyi sıfırdan sistem:** `transformer_style10_ton_kaydirma` + `renderer_flow_main` + Vocos.
- **Neden bu soru?**
  - **Ses kalitesinin tavanı:** Sıfırdan sistemde ses VQ-VAE token'larından renderer ve Vocos ile 22 kHz'de kuruluyor. Seviye merdiveni testinde token'ların dördü de gerçekken bile melodi puanı 3,35–3,60'ta kaldı.
  - **Asıl kayıp üretimde:** Kayıp token'lar üretilince oluşuyor. Tam üretimde puan yaklaşık 1,5–1,75'e düşüyor.
  - **İki farkı birden çözen yaklaşım:** ACE-Step'in pilotta güçlü çıkmasının iki teknik nedeni var:
    - 48 kHz'lik güçlü bir sıkıştırıcı,
    - kesikli token yerine sürekli gizilde flow matching.
  - **Ayırma:** Ön eğitimin büyüklüğünü ayrıca kopyalayamayız. Bu pilot, mimarinin ve sıkıştırıcının payını ön eğitimin payından ayırmaya çalışır.

## 2. Kurulum

### Sıkıştırıcı (hazır, dondurulmuş)

- `tools/ACE-Step-1.5/checkpoints/vae`: AutoencoderOobleck, 48 kHz stereo, 322 MB.
- Gizil: Saniyede 25 kare × 64 kanal (örnekleme oranı 1.920).
- Gizil, ACE-Step'in eğitimde kullandığı yolla çıkarılır. Hangi yol olduğu (ortalama mı, örnekleme mi, ölçekleme katsayısı) hız testinde koddan okunup buraya değil `README.md`'ye yazılır.
- Kanal başına ortalama ve standart sapma train gizillerinden hesaplanır. Üretici normalize edilmiş gizil görür.

### Veri

- **Train:** Bütün train parçaları (3.001 parça, 202,6 saat), parçanın tamamı. Stil oranları train'deki gibidir.
- **Validation:** 299 validation parçası; yalnızca validation kaybı ve ölçüler için.
- **Test:** Kullanılmaz, mühürlü kalır.
- **Disk:** Gizil yaklaşık 2,3 GB (float16), validation yaklaşık 0,25 GB. Yer yeterli, hiçbir dosya silinmez.

### Üretici (sıfırdan)

- **Mimari:** Flow matching DiT. Girdi 30 saniyelik pencere (750 kare × 64 kanal), kare başına bir konum.
- **Boyut:** Mevcut Transformer'la aynı: 12 katman, boyut 512, 8 kafa, ff × 4, dropout 0,1, yaklaşık 40 milyon parametre.
- **Koşul:** Stil (10 stil, `transformer_style10` ile aynı etiketler). Zaman adımı ve stil adaLN ile verilir. Eğitimde %15 boş koşul (CFG için; mevcut Transformer'la aynı oran).
- **Hedef:** Rectified flow (doğrusal yol, hız tahmini). Zaman adımı logit-normal (0, 1).
- **Pencereler:** Parçanın içinden rastgele 30 saniye. Seçim stil ve sanatçı dengesiyle yapılır (`style_balance_power` 0,5, `artist_balance_power` 0,5, mevcut Transformer'la aynı).
- **Eğitim:**
  - AdamW, lr 3e-4, weight decay 0,1, warmup 2.000 adım, cosine, grad clip 1,0, batch 16, bf16, seed 0.
- **Validation kaybı:**
  - Her validation parçasının ortadaki 30 saniyesi kullanılır.
  - 4 sabit gürültü ve zaman adımı çekilişi yapılır (seed 1234), CFG kapalı.
  - 2.000 adımda bir ölçülür, sabır 8 ölçüm.
  - `best.pt` = en düşük validation kaybı.
- **Adım sayısı:** `max_steps` = min(100.000, ⌊10 saat / ölçülen adım süresi⌋). Adım süresi hız testinde ölçülür ve log'a yazılır.
- **Üretim:**
  - Euler, 50 adım, CFG 3.
  - 30 saniye üretilir, 5–25 saniye kesilir.
  - Grup n için seed n.
  - Bu ayarlar sonuç görülmeden sabitlenir. Ayar taraması yapılırsa "keşif amaçlı" diye ayrıca etiketlenir ve kararı değiştirmez.

## 3. İlk kontrol: sıkıştırıcı verimizi taşıyor mu? (eğitimden önce, dinleme yok)

- **Kesitler:** LoRA v2'nin 40 sıralama istemindeki validation parçaları, stil başına 4 (`hazir_model_pilotu/v2/siralama_istemleri.json`). Her parçanın ortadaki 20 saniyesi.
  - **Değişiklik (24 Kasım 2026, hiçbir ses kodlanmadan):** İlk metinde burada "pilot istemleri dışından 40 yeni parça, `random.Random(41)`" yazıyordu. New age'de kullanılmamış yalnızca 3 validation parçası kaldığı için bu seçim yapılamadı ve betik daha ilk adımda durdu.
  - Bu kontrolde dinleme yok, o yüzden daha önce dinlenmiş parçaları kullanmak bir sakınca yaratmıyor. Kullanılmamış parçalar §6'ya kalıyor (new age'de 3 parça, gereken 2).
  - Değişiklik `uretim.log`'a eski ve yeni özetle yazıldı.
- **Karşılaştırılan:** Bu kesitler VAE ile kodlanıp geri çözülür ve gerçek kesitlerle karşılaştırılır.
- **Ölçüler:** PQ (Audiobox Aesthetics; LoRA v2'de kulakla uyumu doğrulandı, ρ = 0,42) ve mel L1.
- **Koşul:** PQ(yeniden kurma) ≥ PQ(gerçek) − 0,3.
- **Koşul sağlanmazsa:** Pilot durur ve karar "**sıkıştırıcı verimize uymuyor**" olur.
- **Not:** Bu kontrol ek olarak bizim gizil çıkarma kodumuzu doğrular: ölçekleme, ortalama ya da örnekleme, kanal düzeni, örnekleme hızı. ACE-Step üretimlerinin kalitesi (PQ 8,15, gerçek müziğimiz 7,79) çözücünün iyi ses verebildiğini zaten gösteriyor. Ama verimizin kodlanıp geri çözülmesi daha önce hiç ölçülmedi.

## 4. Kısa deneme kapısı (eğitimin içinde)

- **Ne zaman:** 2 saatlik eğitimden sonraki ilk validation ölçümünde.
- **Nasıl:** Eğitim kodu `best.pt` ile 10 kesit üretir, stil başına 1.
- **Durma koşulu:** Aşağıdakilerden biri olursa eğitim kendiliğinden durur ve karar "**kısa denemede başarısız**" olur:
  - kesitlerin yarısından fazlası sessiz (tepe < 1e-3) ya da NaN,
  - 10 kesitin PQ ortalaması < 5,0,
  - 10 kesitin PQ ortalaması < PQ(gürültü tabanı) + 0,5.
- **Gürültü tabanı:** Kapı her çalıştığında, aynı 10 seed ile modelden geçmeyen saf gürültü gizili üretilir, gerçek kanal istatistikleriyle (ortalama, standart sapma) ölçeklenir, VAE ile çözülür ve aynı kesimle PQ'su ölçülür.
- **Gerekçe:** 5,0, sıfırdan sistemin PQ'sunun (7,06) çok altında. Yalnızca çökmüş eğitimi yakalamak için.
  - **Değişiklik (24 Kasım 2026, eğitim başlamadan):** Kod denemesinde eğitilmemiş model gürültüyü olduğu gibi bıraktı. VAE bu gürültü gizilini çözünce PQ 5,88 çıktı ve 10 kesitin hiçbiri sessiz değildi. Yani yalnızca 5,0 eşiği çökmüş eğitimi yakalamıyordu. Gürültü tabanı koşulu bu yüzden eklendi, kullanıcı onayıyla. Eski özet ve yeni özet `uretim.log`'da.

## 5. Güvenlik kontrolü (dinlemeden önce)

- **Kesitler:** `best.pt` ile 40 kesit üretilir (§3'teki 40 parçanın stilleri, seed 2000 + sıra).
- **Ezberleme (E1):** LoRA v2/v3 ile aynı tanım.
  - Ölçü: Kesit penceresinin train pencerelerine en yüksek CLAP kosinüsü.
  - Eşik: Validation parçalarında aynı değerin 99. yüzdeliği.
  - Kural: Kesitlerin %20'sinden fazlası eşiği geçerse karar "**ezberleme**" olur ve dinleme yapılmaz.
- **Raporlanan (karar dışı):** PQ ve KAD.

## 6. Son kör dinleme (karar burada)

- **Gruplar:** 20 grup, stil başına 2.
  - Gerçek kesitler, daha önce hiçbir dinlemede kullanılmamış validation parçalarından gelir: pilot istemleri ve sıralama istemleri dışarıda bırakılır (`random.Random(43)`).
- **Kesitler:** Her grupta 4 kesit:

  | Koşul | Ne? |
  |---|---|
  | gercek | Parçanın ortadaki 20 saniyesi |
  | sifirdan | `transformer_style10_ton_kaydirma`; mevcut değerlendirme ayarı (CFG 3, sıcaklık 1,0, top-k 250), renderer + Vocos |
  | hibrit | Bu pilotun `best.pt`'si |
  | ace_sifir | İnce ayarsız ACE-Step; aynı stil metni, 8 adım. Üst referans |

  - Üretici koşullarında grup n için seed n.
  - sifirdan ve hibrit yalnızca stil etiketiyle koşullanır. ace_sifir'e "<stil>, instrumental" metni verilir.
- **Sunum:** Sıra ve harfler `random.Random(47)` ile karıştırılır. 44,1 kHz mono, −20 LUFS.
- **Sorular:** Melodi, kalite, stil; 1–5 puan, önceki testlerle aynı tanımlar. Tek dinleyici.
- **Ana testler:** Grup bazında iki yönlü Wilcoxon, Holm düzeltmesi (2 test), α = 0,05.
  - H1 = hibrit − sifirdan, kalite puanı.
  - H2 = hibrit − sifirdan, melodi puanı.
- **Raporlanan (karar dışı):**
  - hibrit − sifirdan stil puanı,
  - hibrit − ace_sifir (üç soru), hazır modele ne kadar uzak olduğunu gösterir,
  - her koşulun gerçek müzikten farkı.
- **16'dan az tam grup varsa analiz yapılmaz.**

| Durum | Karar |
|---|---|
| H1 ve H2 anlamlı ve pozitif | **Hibrit yol işe yarıyor.** Arayüze üçüncü sistem olarak eklenir. Sonraki adım uzun eğitimdir, ayrı ön kayıtla |
| Yalnızca biri anlamlı ve pozitif | **Kısmi.** Arayüze eklenir. Sonraki deney zayıf kalan yönü hedefler |
| İkisi de anlamlı değil, ortalamalar ≥ 0 | **Fark gösterilemedi.** Sıfırdan sistem olduğu gibi kalır |
| Herhangi biri anlamlı ve negatif | **İşe yaramadı.** Hibrit yol bu kurulumla bırakılır |

Hiçbir dinleme kesiti, dinleyerek ya da ölçüme bakarak değiştirilmez veya yeniden üretilmez. Teknik bir hata olursa (sessiz dosya, NaN, yarıda kesilme) kesit yeniden üretilir ve log'a yazılır.

## 7. Bilinen sınırlar

- **Sıkıştırıcının payı:** Sıkıştırıcı ACE-Step'in büyük ön eğitim verisiyle eğitildi. Kazancın bir kısmı ondan gelir; bu pilot o payı ayıramaz. §3 yalnızca sıkıştırıcının tek başına ne kadar iyi olduğunu gösterir.
- **İki fark birden:** Hibrit ile sıfırdan sistem arasında iki fark var:
  - sıkıştırıcı,
  - üretici türü (flow matching ve token).

  Olumlu bir sonuç, hangisinin işe yaradığını ayırt etmez. Ayırmak için sonraki deney, aynı DiT'i kendi sıkıştırıcımızın sürekli gizilinde eğitmek olur.
- **Ön eğitim verisi:** ACE-Step'in ön eğitim verisi FMA içeriyor olabilir. E1 bu yüzden zorunludur.
- **Tek dinleyici, 20 grup:** Küçük farkları gösteremez.
