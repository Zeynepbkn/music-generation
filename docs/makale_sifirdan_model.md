# Sıfırdan eğitilmiş müzik üretim sistemi: en iyi model ve ona varan yol

*Makale taslağı için anlatı metni. Tarih: 1 Aralık 2026. Sayıların ayrıntılı tabloları ve kaynak dosyaları
`docs/makale_deneyler.md` dosyasındadır; bu metin onları bir hikâye olarak bir araya getirir. Dondurulmuş model:
`models/sifirdan_en_iyi_2026-11-19/`.*

## Özet

Bu çalışmada, önceden eğitilmiş hiçbir bileşen kullanmadan, tek bir tüketici GPU'su (RTX 5060 Ti, 16 GB) üzerinde
stil koşullu bir enstrümantal müzik üretim sistemi geliştirdik.

**Sistem.** Dört parçalı bir zincirden oluşur:
1. Mel spektrogramı ayrık token'lara çeviren artık vektör nicemlemeli bir otokodlayıcı (RVQ VQ-VAE).
2. Bu token'ları stil etiketiyle üreten, yalnızca çözücüden oluşan bir Transformer.
3. Token'lardan mel spektrogram kuran bir flow matching renderer.
4. Mel'i sese çeviren bir Vocos vocoder'ı.

Toplam boyut yaklaşık 89 milyon parametre; eğitim verisi 202,6 saatlik, 10 stile ayrılmış sakin enstrümantal müzik.

**En iyi sistem.** Eğitim verisinin ton kaydırılmış kopyalarıyla eğitilen Transformer'ı (`transformer_style10_ton_kaydirma`) kullanır.

**Sonuç.** Kör dinlemelerde bu sistemin ürettiği kesitler, gerçek müziğe göre 5 üzerinden yaklaşık 2–3 puan geride kaldı. Ses zinciri gerçek müziği yüksek sadakatle yeniden kurabildiği halde, Transformer'ın sıfırdan ürettiği müzikte melodi algılanmadı.

**Bulgu ve katkı.** Bir dizi kontrollü deneyle bu açığın kaynağının ses temsili ya da örnekleme ayarları değil, üretici modelin bu veri ve model ölçeğinde müzikal yapıyı öğrenememesi olduğunu gösterdik. Makalenin katkısı, iyi müzik üreten bir sistemden çok, düşük kaynaklı sıfırdan eğitimin sınırlarının ön kayıtlı deneylerle belgelenmesidir.

## 1. Veri

Veri seti esas olarak MTG-Jamendo'dan derlendi.

**Ek kaynaklar.** Ayrıca toplanan bir lofi koleksiyonu ve Free Music Archive (FMA) parçaları kullanıldı. FMA parçalarının her biri eğitime girmeden önce kulakla dinlenerek onaylandı.

**Seçim ölçütü: sakin, vokalsiz müzik.**
- Enerjik ve vokalli parçalar etiketlerine göre dışlandı.
- Electronic, newage ve soundtrack stillerinde yalnızca "sakin" etiketli parçalar tutuldu.
- Dinleme turlarında vokal, yapay zekâ üretimi ya da stile uymadığı fark edilen parçalar çıkarıldı.

**Stiller.** 10 stil: ambient, chillout, classical, easy listening, electronic, jazz, lofi, new age, soundtrack ve diğer.

**Bölmeler.** Veri, stil oranlarını koruyarak ve sanatçı sızıntısını önleyerek eğitim, doğrulama ve test bölümlerine ayrıldı. Bir sanatçının bütün parçaları tek bir bölümdedir.
- Doğrulama (299 parça, 20,5 saat) ve test (297 parça, 19,6 saat) bölümleri 5 Kasım 2026'da mühürlendi.
- Sonradan eklenen her parça yalnızca eğitim setine girdi.
- Eğitim seti dinleme onaylı eklemelerle 2.310 parçadan (157,6 saat) 3.001 parçaya (202,6 saat) büyüdü.
- Test seti hiçbir model seçiminde kullanılmadı.

**Ön işleme.** Ses tek kanala indirildi, 22.050 Hz'e örneklendi ve −20 LUFS'a normalize edildi. 128 bantlı mel spektrogramlar (n_fft 1.024, hop 256) çıkarıldı.

## 2. Son sistemin mimarisi

**Ses temsili.** Dört seviyeli artık vektör nicemlemeli bir VQ-VAE (17,7 M parametre).
- Mel spektrogramı zamanda dört kat sıkıştırır; her seviyede 1.024 kod vardır.
- Saniyede 21,5 token karesi, yaklaşık 861 bit/sn üretir.
- Tek kod kitaplı ve sekiz kat sıkıştıran alternatiflere göre melodiyi belirgin biçimde daha iyi korudu: gerçek ve yeniden kurulan kromagram arasındaki korelasyon 0,83.

**Üretici.** 12 katmanlı, 512 boyutlu, 8 dikkat başlı, yalnızca çözücüden oluşan bir Transformer (43,1 M parametre).
- RVQ seviyelerini MusicGen'in gecikme düzeniyle (delay pattern) sıralar.
- Ön ek olarak yalnızca parçanın stilini (`genre:<stil>`) ve iki zaman koşulunu (pencere başlangıcı, toplam süre) alır.
- Eğitimde pencerelerin %15'i koşulsuz bırakılır; üretimde sınıflandırıcısız yönlendirme (CFG 3) kullanılır.
- Bağlam penceresi 1.024 token sütunu, yaklaşık 47,6 saniye.

**Ses kurucu.** Token'lardan mel spektrogramı doğrudan VQ-VAE çözücüsü yerine flow matching ile eğitilmiş bir U-Net (14,9 M parametre) kurar.
- Bunun nedeni, çözücünün hızlı zamansal değişimleri ortalayarak boğuk ses üretmesiydi.
- Renderer zamansal ayrıntıyı gerçek düzeye taşıdı (gerçeğe oranla 0,45'ten 0,99'a). Bedeli, kromagram sadakatinde küçük bir düşüş oldu (0,82'den 0,75'e).

**Vocoder.** Sıfırdan eğitilmiş bir Vocos (13,6 M parametre).
- Başlangıçta kullanılan Griffin-Lim'in yerini aldı.
- Kör dinlemede Vocos, gerçek mel ile 40 kesitin 25'inde, renderer'ın ürettiği mel ile 20 kesitin 18'inde referansa daha yakın bulundu. Griffin-Lim hiçbir kesitte tercih edilmedi.
- Gerçek ve üretilmiş mel arasındaki dağılım farkı ölçüldü; vocoder'ın üstünlüğünün %86'sı korunduğu için ince ayar gerekmedi.

## 3. En iyi modele giden yol

### 3.1 Etiketlerden stile

**İlk Transformer.** Jamendo'nun 141 tür, enstrüman ve ruh hali etiketiyle koşullandı.
- Öğretmen zorlamalı ölçümler modelin bu etiketleri neredeyse hiç kullanmadığını gösterdi: başka stilden bir parçanın etiketleri verildiğinde kayıp değişmiyordu.
- Ürettiği müziğin büyük çoğunluğu, istenen stilden bağımsız olarak, eğitim setinde baskın olan jazz ve lofi profiline benziyordu.

**Yalnızca stil koşulu.** Koşul, her parçanın tek bir stil etiketine indirildi. Mimari, veri ve ayarlar aynı tutuldu.
- Üretimlerin istenen stile benzeme oranı %17,5'ten %40'a çıktı; bu, gerçek token'ların aynı ölçüdeki değerine (%37,5) eşit.
- Melodiyle ilişkili ölçüler de anlamlı biçimde iyileşti. Ancak kör dinlemede iki model arasında fark duyulmadı.

### 3.2 Melodinin kaybolduğu yerin bulunması

İlk kör dinlemede dinleyici üretimleri gerçek müzikten neredeyse her zaman ayırt etti (30 kesitin 27'si). Müzikalite puanı gerçekte 4,4, üretimlerde 1,6–2,0 oldu. Dinleme notları kısa döngülerden değil, uğultudan, durağan bir sesten ve sessizliklerden söz ediyordu.

**Kaybın yeri.** Aynı parçalar zincirin her aşamasından geçirilerek dinlendi.
- Melodi; mel dönüşümünde, Griffin-Lim'de ve gerçek token'lardan renderer ile yeniden kurulumda büyük ölçüde korundu.
- Gerçek token'lardan Transformer üretimine geçildiğinde melodi puanı 2,5 puan düştü.

Bu bulgu sonraki bütün deneylerin çıkış noktası oldu: **sorun ses zincirinde değil, üretici modeldeydi.**

**Hangi seviye?** Bir "seviye merdiveni" testinde RVQ seviyeleri tek tek gerçek değerleriyle sabitlendi.
- Melodiyi tek başına 0. seviyenin değil, 0, 1 ve 2. seviyelerin birlikte taşıdığı görüldü.
- Yalnızca 0. seviye gerçek tutulduğunda melodi puanı 2,15, ilk üç seviye gerçek tutulduğunda 3,60 oldu.

### 3.3 Denenen ve işe yaramayan yollar

Bu teşhisten sonra üretici tarafında birkaç hipotezi ön kayıtlı karar kurallarıyla sınadık. Her deneyde karar kuralı eğitimden önce yazıldı ve SHA-256 özeti eğitim loguna kaydedildi.

- **Örnekleme ayarları.** CFG, sıcaklık ve top-k'nın 24 bileşimi tarandı. Top-k'yı kapatmak ölçümlerde nota değişimini gerçek düzeye taşıdı, ama kör dinlemede hiçbir ayar tabandan anlamlı biçimde iyi bulunmadı.
- **İnce seviyelerde düşük sıcaklık.** Melodi puanını değiştirmedi; 80 kesitin 70'i en düşük puanı aldı.
- **İki aşamalı model.** 0. seviyenin tamamını görerek ince seviyeleri dolduran ayrı bir model, ince seviyelerin tahmin kaybını 0,3–0,4 nat düşürdü. Kulakta eski modelle aynı puanı aldı (2,40'a karşı 2,45; p = 0,83).
- **Melodiyi tek seviyede toplamak.** VQ-VAE'ye seviye bırakma ve kromagram tahmin eden bir yardımcı hedef eklendi. Bu, kromagram korelasyonunu belirgin biçimde artırdı, ancak iki farklı ses kurucuyla da kulakta fark yaratmadı. Ölçü, modele doğrudan hedef olarak verildiğinde melodi göstergesi olma özelliğini yitirdi.
- **Kroma ve nota rehberli koşullama.** Donmuş tabana eklenen kromagram rehberli bir adaptör, doğru rehberle validation kaybını düşürdü, ama melodi puanında sıfır fark gösterdi (2,05'e karşı 2,05). Basic Pitch notalarıyla yapılan küçük pilot da takip edilebilir bir melodi üretmedi.

Bu sonuçların ortak özelliği, **validation kaybındaki iyileşmenin kulakta melodiye dönüşmemesidir.** Bu, makalenin metodolojik bulgularından biridir: düşük kaynaklı müzik üretiminde kayıp ve onunla ilişkili otomatik ölçüler, insan algısının güvenilir bir vekili değildir.

### 3.4 Verinin önemi ve ton kaydırma

**Yarım veri deneyi.** Stil koşullu model eğitim verisinin yarısıyla yeniden eğitildi; validation kaybı 0,63 nat kötüleşti ve ezberleme daha erken başladı. Bu, sistemin veri miktarıyla sınırlı olduğunu gösteren en açık kanıttı.

**Veri büyütme.** Eğitim seti, dinleme onaylı eklemelerle 3.001 parçaya çıkarıldı. Bu veride eğitilen taban model (`transformer_style10_veri3001`) validation kaybını 5,383'ten 5,224'e indirdi.

**Ton kaydırma.** Yeni beste toplamadan veriyi çoğaltmak için, eğitim parçalarının ±1 ve ±2 yarım ton kaydırılmış kopyaları üretildi.
- Kaydırma Rubber Band ile, örnekleme hızı düşürülmeden önce yapıldı. Bu sıra önemliydi: önce örnekleme hızını düşürüp sonra aşağı kaydırmak üst frekans bandını boşaltıp sesi boğuklaştırıyordu.
- Kaydırmanın doğruluğu ve doğallığı eğitimden önce ölçümle ve kör dinlemeyle denetlendi.
- Eğitimde pencerelerin yarısı orijinal parçalardan, yarısı kopyalardan geldi; doğrulama yalnızca orijinal parçalarla yapıldı.

**Sonuç.**
- Validation kaybı 5,224'ten **4,792'ye** indi (−0,43 nat). Ön kayıttaki eşik −0,02 nat idi.
- Model 100.000 adım eğitildi ve en iyi değerine son adımda ulaştı; erken durmadı.
- Ön kaydın kulak ölçütü için planlanan ayrı karşılaştırmalı dinleme yapılmadı. Bu nedenle, kurala göre ton kaydırmanın melodiyi iyileştirdiği iddia edilmez.

En düşük validation kaybına sahip bu model, sonraki bütün karşılaştırmalarda sıfırdan sistemin temsilcisi ve arayüzün varsayılanı oldu.

**Boyut taraması.** Optuna ile yapılan kısa bir tarama (15 M–122 M parametre, 15.000 adım), 768 boyutlu ve 8 katmanlı bir modelin aynı bütçede daha düşük kayıp verdiğini gösterdi (5,055'e karşı 5,303). Ancak kaybın kulağı izlemediği önceki bulgular nedeniyle tam eğitime geçilmedi.

## 4. En iyi sıfırdan sistemin değerlendirilmesi

En iyi sistem, farklı zamanlarda ve farklı parçalarla yapılmış üç bağımsız kör dinlemede gerçek müzik ve başka sistemlerle karşılaştırıldı. Her dinlemede kesitler aynı ses yüksekliğine getirildi ve kaynaklar karışık sırada sunuldu. Dinleyici tek kişi ve projenin yazarıdır.

| Karşılaştırma | Gerçek müzik (melodi / kalite / stil) | Sıfırdan sistem (melodi / kalite / stil) | Hazır model ACE-Step, ince ayarsız |
|---|---|---|---|
| Hazır model pilotu, 20 grup | 4,70 / 4,75 / 4,65 | 2,10 / 1,90 / 2,10 | 4,15 / 4,15 / 4,35 |
| Hibrit pilotu, 20 grup | 4,85 / 4,85 / 4,75 | 1,90 / 1,55 / 1,85 | 3,45 / 3,70 / 3,80 |

İki dinlemede de sıfırdan sistem gerçek müziğin yaklaşık 2,5–3 puan, büyük bir hazır modelin (ACE-Step 1.5) ise yaklaşık 1,5–2 puan gerisinde kaldı.

**Hibrit karşılaştırma.** Tek başına "sıfırdan sistem kötü" sonucundan daha bilgilendirici olan karşılaştırma budur.
- **Kurulum:** Ses temsili hazır modelin güçlü ses otokodlayıcısıyla değiştirildi ve bu gizil uzayda kendi difüzyon Transformer'ımız (40,9 M parametre) sıfırdan eğitildi.
- **Doku iyileşti:** Üretilen sesin gerçek müziğe dağılımsal uzaklığı (CLAP gömmeleriyle KAD) 162,9'dan 28,6'ya indi.
- **Kulak değişmedi:** Melodi (1,60'a karşı 1,90) ve kalite puanları sıfırdan sistemden farklı değildi (Holm düzeltmeli p = 0,61).
- **Sonuç:** Daha iyi bir ses temsili tınıyı gerçeğe yaklaştırdı, ama müzikal yapıyı getirmedi. Bu da darboğazın temsil değil üretici olduğunu bağımsız bir yoldan doğruladı.

## 5. Tartışma

**Neden yetmedi?** Literatürde sıfırdan eğitilip melodik müzik üretebilen en küçük sistemlerle karşılaştırıldığında, kurulumumuz üç eksende onların altında kalıyor:
- **Veri:** 202 saat; onlarda 457–3.777 saat.
- **Model:** ~43 M; onlarda 120–300 M parametre.
- **Koşul:** 10 sınıflı stil etiketi; onlarda serbest metin açıklamaları.

Yarım veri deneyinin gösterdiği güçlü veri bağımlılığı bu yorumla tutarlıdır. Bu bulgular "küçük veride melodi öğrenilemez" demek değildir; bizim ölçeğimizde, denediğimiz mimari ve hedeflerle öğrenilemediğini gösterir.

**Metodolojik dersler.**
1. **Kayıp kulağı izlemedi.** Validation kaybı ve ona bağlı otomatik ölçüler, insan algısının güvenilir bir vekili olmadı. Birçok müdahale kaybı belirgin biçimde iyileştirdi ama kulakta fark yaratmadı.
2. **Ön kayıt işe yaradı.** Karar kuralları eğitimden önce yazıldığı için, umut verici görünen ölçüm sonuçları dinleme kanıtı olmadan başarı olarak raporlanmadı.
3. **Aşama aşama teşhis işe yaradı.** Zincirin her aşamasını gerçek girdilerle ayrı ayrı dinlemek, sorunun yerini kesin biçimde gösterdi ve ses zincirine harcanabilecek emeği doğru yere yönlendirdi.

## 6. Sınırlılıklar

- **Dinleyici:** Bütün kör dinlemelerde tek dinleyici vardı ve bu kişi projenin yazarıdır. Sonuçlar bağımsız dinleyicilerle tekrarlanmalıdır.
- **Grup sayısı:** Dinlemeler çoğunlukla 20 gruptan oluştu, bu da yalnızca büyük farkları gösterebilir.
- **Model seçimi:** Validation seti hem model seçiminde hem dinlemelerde kullanıldı. Mühürlü test seti son karşılaştırma için saklandı.
- **Seed:** Eğitimler tek seed ile yapıldı.
- **Ton kaydırma:** Kulakla doğrulanmış bir melodi kazancı iddia edilmez.
- **Lisans:** Bazı lofi parçalarının lisansı doğrulanmayı bekliyor.

## 7. Durum ve sonraki adım

Hibrit yolun büyütülmüş sürümü (120,7 M parametre, QK-norm, EMA, MIDI-REPA; `experiments/hibrit_v2_repa/`) 2 Aralık 2026'da ön kayıtlı kör dinlemeyle değerlendirildi. Melodi puanı sıfırdan sistemin 1,70'ine karşı 2,55 oldu (20 grubun 14'ünde yüksek, 2'sinde düşük). Fark ham testte anlamlıydı (p = 0,029), ancak ön kayıtlı Holm düzeltmesinden sonra sınırın hemen üstünde kaldı (p = 0,057). Bu yüzden ön kayıtlı karar "fark gösterilemedi" oldu. Otomatik ölçülerin tamamı (FAD, KAD, CLAP stil, KL-PaSST, melodi istatistikleri) büyük modeli öne koydu.

Kullanıcı kararı (1 Aralık 2026) gereği sıradaki yol hazır bir müzik modelinin ince ayarıdır. Bu belgedeki sıfırdan sistem, o çalışmada karşılaştırma tabanı olarak kullanılacaktır.

## Model kaydı

| Bileşen | Deney | Dondurulmuş kopya |
|---|---|---|
| VQ-VAE | `experiments/vqvae_rvq4_x4_main` (150.000 adım) | `models/sifirdan_en_iyi_2026-11-19/vqvae_rvq4_x4_main_best.pt` |
| Transformer | `experiments/transformer_style10_ton_kaydirma` (100.000 adım, val 4,7916) | `…/transformer_style10_ton_kaydirma_best.pt` |
| Renderer | `experiments/renderer_flow_main` (100.000 adım) | `…/renderer_flow_main_best.pt` |
| Vocos | `experiments/vocos_main` (200.000 adım) | `…/vocos_main_best.pt` |

SHA-256 özetleri `models/sifirdan_en_iyi_2026-11-19/SHA256SUMS.txt` dosyasındadır. Dosyalar salt okunurdur.
