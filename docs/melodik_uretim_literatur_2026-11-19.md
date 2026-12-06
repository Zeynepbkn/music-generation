# Daha melodik üretim: literatür ve proje için karar notu

Tarih: 19 Kasım 2026. Kapsam: birincil makaleler, 2019–2026. Bu belge sistematik meta-analiz değildir;
mevcut projenin sorunu için hedefli taramadır. Makale bulguları ile projeye yönelik öneriler ayrı belirtilmiştir.
Yeni eğitim başlatılmadı.

## Projedeki başlangıç noktası

Son küçük dinlemede gerçek mel → Vocos ve gerçek token → renderer → Vocos yolları 4,50/5,
ton kaydırmalı Transformer'ın bağımsız üretimleri 1,25/5 aldı. Kaynak:
`../experiments/transformer_style10_ton_kaydirma/melodi_teshis/puanlar.csv` ve cevap anahtarı.
Bu dört örnekte temsil/sentez zinciri gerçek müzikteki melodiyi koruyabiliyor. Üretim açığı var; bunun tek
nedeninin Transformer mimarisi olduğu kanıtlanmış değil. Üretilen token dağılımı ile renderer'ın etkileşimi de açık.

Mevcut Transformer tür ve zaman bilgisiyle akustik token üretiyor. Açık bir nota/melodi veya akor zaman çizelgesi
almıyor. Daha düşük validation loss, bu çizelgenin kendiliğinden öğrenildiğini göstermiyor.

Tekrarlanmayacak yollar:

- CFG/top-k taraması: `../experiments/ornekleme_dinleme_transformer_style10/README.md`; kulakta anlamlı kazanç yok.
- İnce seviyelerde sıcaklık taraması: `../experiments/ince_seviye_sicaklik_testi_transformer_style10/README.md`; başarılı aday yok.
- Ayrı ince-seviye modelinin daha düşük kaybı: `../experiments/asama2_nedensel_ince_seviye_modeli/README.md`;
  yeni–eski melodi farkı −0,05, p=0,83.
- Seviye bırakma/kroma yardımcı hedefiyle melodiyi ilk RVQ seviyesinde toplama:
  `../experiments/sifirdan_adim1b_kisa_renderer_denemeleri/README.md`; kulakta doğrulanmadı.

## Makaleler neyi gösteriyor?

### 1. MusicGen — açık melodik koşul

Copet vd., *Simple and Controllable Music Generation*, NeurIPS 2023, bölüm 4.2 ve Tablo 2.
Model, zamana bağlı kromagramla koşullanabiliyor. Verilen referans melodiye uyum, insan ve kroma-benzerliği
ölçümleriyle değerlendiriliyor. Bu, referansı izleme kanıtıdır; yalnız türden özgün ve iyi melodi bestelemenin
aynı kanıtı değildir. Eğitim ölçeği 20 bin saat, dolayısıyla küçük veriye doğrudan başarı aktarımı yapılamaz.
12 sınıflı kroma oktav bilgisini kaybeder; tek başına eksiksiz nota transkripsiyonu sayılmaz.

[Makale](https://proceedings.neurips.cc/paper_files/paper/2023/file/94b472a1842cd7c56dcb125fb2765fbd-Paper-Conference.pdf)

### 2. JASCO — zamanla hizalanmış nota, akor ve ritim koşulları

Tal vd., *Joint Audio and Symbolic Conditioning for Temporally Controlled Text-to-Music Generation*, 2024.
Melodi/akor gibi yerel koşulları akustik latentlerle zaman ekseninde hizalayan bir flow-matching sistemidir.
Tablo 3'te melodi koşullu JASCO'nun melodiye uyum puanı 89,3, aynı koşullu MusicGen'in 83,6'dır; genel kalite
ayrı değerlendirilir. Bu sayı bizim “melodi duyuluyor mu?” ölçeğimizle aynı değildir. Çalışma 20 bin saat veri ve
hazır bileşenler kullanır; bütün sistemi bizim veride sıfırdan kopyalama önerisi değildir.

[Makale, yöntem ve sonuçlar](https://arxiv.org/html/2406.10970v1)

### 3. MusiConGen — Transformer'a akor/ritim bilgisi eklemek

Lan vd., *MusiConGen: Rhythm and Chord Control for Transformer-Based Text-to-Music Generation*, 2024.
Zamanla değişen akor, vuruş ve BPM bilgisiyle MusicGen üzerinde koşula uyumu artırır. Hazır 1,5B MusicGen-Melody
kullanır; deneyler 4 RTX-3090 üzerinde yapılmıştır. Dolayısıyla “az veri ve tek GPU ile sıfırdan çözülmüş” örneği
değildir. Bizim için değerli olan, tür etiketinden daha ayrıntılı yerel koşul verme fikridir. Akora uyum,
tek başına takip edilebilir ana melodi garantisi değildir.

[Makale](https://arxiv.org/html/2407.15060v1)

### 4. REMI / Pop Music Transformer — notaları ve müzikal zamanı doğrudan modellemek

Huang ve Yang, *Pop Music Transformer*, ACM Multimedia 2020. Sembolik piyano üretiminde vuruş ve ölçü bilgisiyle
müzikal temsil düzenlenir; makale daha iyi ritmik yapı bildirir. Akustik RVQ token'larıyla aynı görev değildir.
Nota/MIDI tabanlı küçük bir besteci, ses üretiminden önce bir plan oluşturmak için araştırılabilir.
Mevcut karışık ses kayıtlarını otomatik olarak kusursuz MIDI'ye dönüştüreceği sonucu çıkmaz; nota verisi gerekir.

[Makale](https://arxiv.org/abs/2002.00212)

### 5. Music Transformer — motif, tekrar ve göreli zaman

Huang vd., *Music Transformer: Generating Music with Long-Term Structure*, ICLR 2019.
Göreli dikkat ile sembolik müzikte uzun yapı ve verilen motiften devam üretimi gösterir. Bu, mevcut akustik
Transformer'a yalnızca RoPE eklemenin aynı sonucu sağlayacağının kanıtı değildir. Projede 10 saniyelik kesitlerde
bile sorun varken, uzun bağlamı artırmak tek başına ilk öncelik yapılmamalıdır; bu son öneri proje çıkarımıdır.

[Yazar kurumunun makale sayfası](https://research.google/pubs/music-transformer-generating-music-with-long-term-structure/)

### 6. MusicLM — anlamsal plan ve akustik ayrıntı

Agostinelli vd., *MusicLM: Generating Music From Text*, 2023. Hiyerarşik modelleme ve melodiyle koşullama örneğidir.
Bu mimari çizgi, önce daha soyut bir müzikal plan, sonra ses ayrıntısı üretme yönünü destekler. Mevcut RVQ'nun
0. seviyesinin böyle bir anlamsal plan olduğu varsayılamaz; eski proje deneyleri de bu ayrımı gerekli kılıyor.

[Makale](https://arxiv.org/abs/2301.11325)

### 7. SongBloom — taslak ve akustik iyileştirme

Yang vd., *SongBloom*, NeurIPS 2025. Otoregresif taslak üretimini diffusion ile ayrıntılandırmayla birleştirir;
çalışmanın bildirdiği kazanımlar şarkı tutarlılığı ve kalitesi üzerinedir. Eğitim verisi yaklaşık 100 bin saattir.
Bu projeye tüm sistemi taşımak yerine, “müzikal taslak” ile “ses ayrıntısı” için ayrı görevler tanımlama fikri
alınabilir. Taslak burada bizim mevcut ilk RVQ seviyemizle eş anlamlı değildir.

[Makale](https://arxiv.org/html/2506.07634v5)

### 8. MusicLayout — üretimden önce açık yapısal plan

Li vd., *MusicLayout*, Ağustos 2026 ön baskı. Bölüm, tekrar, varyasyon ve enstrüman düzenini açıklayan ara planı
önce üretip ses token'larını buna koşullar. Eş veriyle yapılan deneyler yapısal kontrolü araştırır.
Hazır ACE-Step tabanı kullanır; hakemli ve küçük ölçekte sıfırdan doğrulanmış bir çözüm diye sunulmamalıdır.
Üstelik uzun şarkı düzenini iyileştirmek, kısa kesitte duyulabilir melodi sorununu otomatik çözmez.

[Makale](https://arxiv.org/html/2608.09035v2)

### 9. When Noise Lowers the Loss — doğru hedefi seçmek

Li, Liu ve Wang, ICASSP 2026. MusicGen deneylerinde bazı gürültü ve sıralama bozulmaları altında loss'un
yanıltıcı davranabildiğini gösterir. Bu, bizim modelin gürültü ezberlediğinin teşhisi değildir; loss'u tek kalite
ölçütü saymamak için ek kanıttır. Çalışma yeni bir modelin melodiyi kesin artıran eğitim reçetesini sunmaz.

[Makale](https://arxiv.org/html/2602.02738v1)

## Bu proje için önerim — literatürden yapılan çıkarım

İlk aday, mevcut kendi eğittiğimiz modele zamanla hizalanmış **melodi koşulu** eklemek. Önce tek bir ek koşul
sınanmalı; aynı anda akor, ritim, yeni codec ve yeni mimari değişmemeli. Codec, renderer ve Vocos başlangıçta
sabit tutulabilir; ihtiyaç duyulmadığı kanıtlanmadan hepsini yeniden eğitmek gereksiz maliyettir.

Önce basit bir nota çizelgesi veya denetlenmiş kroma rehberiyle “verilen çizgiyi ses olarak takip edebiliyor mu?”
sorusu çözülmeli. Koşulun modele gerçekten verilmesi ve bununla ek eğitim yapılması gerekir. Mevcut modele
yalnız arayüzden nota girmek veya çıkarım sırasında yeni bir tensör eklemek yeterli değildir.

Bu yaklaşım, codec'e kroma yardımcı kaybı ekleyip melodiyi 0. RVQ seviyesine sıkıştırma denemesinden farklıdır:
melodik çizgi üretim boyunca ayrı ve açık girdidir. Yine de aynı veri üzerinde başarılı olacağı gösterilmemiştir.

Başarı sağlanırsa ikinci görev, türden yeni bir nota/akor planı üreten küçük bir planlayıcıdır. Son hedefin akışı:

`tür → yeni melodik plan → planla koşullanan ses token'ları → renderer → Vocos`

Referans veya elle girilmiş planla alınan iyi sonuç, yalnız türden bağımsız besteleme başarısı sayılmaz.
Tam hedef için planlayıcının da yeni, tutarlı müzik üretmesi ve ayrıca değerlendirilmesi gerekir.

## Yeni uzun eğitimden önce pilot

1. Train parçalarından çıkarılacak rehberleri görsel ve işitsel olarak denetle. Çok sesli mikslerde bas veya
   eşlik baskın notası ana melodiyle karışabilir. Hazır bir çıkarıcı kullanılacaksa “sıfırdan” kapsamına etkisini
   açıkça kaydet; doğrudan sinyal işleme veya elle girilen nota planı da seçeneklerdir.
2. Mevcut validation/test ayrımlarını koru. Koşullu görevin validation girdisi olarak referans çizgiyi kullanmak
   açıkça ilan edilir; bunun koşulsuz test olmadığı belirtilir. Test kümesi model seçimine açılmaz.
3. Ton kaydırılmış token kullanılıyorsa rehber notalar/kroma da aynı miktarda kaydırılmalı; aksi hâlde model
   çelişkili eşleşmeler öğrenir. İlk pilotta artırmayı kapatmak bu kontrolü basitleştirebilir.
4. Eş hesaplama bütçeli küçük pilotta mevcut üretim ile koşullu adayı karşılaştır; koşulu sıfırlama/karıştırma
   kontrolü, modelin gerçekten rehberden yararlanıp yararlanmadığını gösterebilir. Bunun için koşul düşürme
   davranışı eğitimde tanımlanmalı; rastgele dağılım dışı girdiler tek başına adil karşılaştırma sayılmaz.
5. Üretimden önce aynı istem ve seed'lerle kör dinleme protokolü yaz. En az 20 eşleştirilmiş grup bir pilot
   tasarım önerisidir, güç analizi sonucu değildir. Melodi duyulabilirliği, müzikal tutarlılık, ses kalitesi ve
   rehbere uyum ayrı puanlanmalı; mümkünse birden fazla dinleyici kullanılmalı.
6. Loss düşse de melodi iyileşmiyorsa uzun eğitime geçme. İyileşme gösterilirse tam eğitimin bütçesi ayrıca ölçülür;
   bu taramadan güvenilir bir saat tahmini çıkmaz.

Optuna hiperparametre taramasının katkısı olabilir; mimariye açık müzikal plan eklemez ve başarı ölçütü loss'tur.
Bu nedenle bir ayar araması ile melodik yapı öğrenme problemini aynı çözüm gibi değerlendirmemek gerekir.

## Alternatiflerin önceliği

| Yol | Öncelik | Neden / sınır |
|---|---|---|
| Açık melodi koşullu küçük pilot | İlk | Mevcut zinciri koruyarak yeni bir hipotezi sınar; ek eğitim gerekir |
| Türden sembolik nota planı üretmek | Pilot başarılıysa ikinci | Bağımsız besteleme hedefini tamamlar; veri/etiket ihtiyacı vardır |
| Daha çok denetlenmiş gerçek veri | Paralel destek | Kopyalar yeni beste çeşitliliği yaratmaz; kazanç büyüklüğü bilinmiyor |
| Hazır müzik modeliyle ince ayar | Ayrı ürün/deney hattı | MusiConGen benzeri yaklaşım; tüm sistemin sıfırdan olduğu iddia edilemez |
| Aynı sıcaklık/top-k veya ilk-seviye deneylerini tekrarlamak | Öncelik değil | Mevcut kör dinlemelerde yeterli kazanç sağlamadı |
| Büyük şarkı modellerini aynen yeniden kurmak | Öncelik değil | Veri, hazır bileşen ve hesaplama ölçeği projeden çok farklı |
