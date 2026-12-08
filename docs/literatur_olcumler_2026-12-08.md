# Literatür notu: nesnel ölçümler, dinleyici yargısı ve benzer çalışmalar

*8 Aralık 2026. Makalenin tartışma bölümü için. Kendi sonuçlarımız: `docs/makale_deneyler.md` §4.22. Makaleler arXiv
sayfalarından ve açık HTML sürümlerinden okundu. Sayılar ve künyeler 8 Aralık 2026'da kontrol edildi.*

## 1. Bizim ölçtüklerimiz (kısa hatırlatma)

Dinlemede yalnızca **melodi** ve **ses kalitesi** puanlandı. Melodi kopuk ya da bozuk olunca stil zaten
anlaşılmadığı için ayrıca stil sorulmadı. Test setinde (297 parça) hesaplanan nesnel ölçümler:

| Ölçüm | Ne ölçüyor |
|---|---|
| FAD (Fréchet Audio Distance), VGGish ve CLAP gömmeleriyle | Üretilen kesitlerin bütününün gerçek kesitlerin bütününe ses özellikleri bakımından benzerliği (düşük daha iyi) |
| KAD (Kernel Audio Distance) | Aynı soru, örnek sayısına daha az duyarlı bir hesapla |
| KL-PaSST | Bir ses sınıflandırıcısının verdiği etiket dağılımının gerçek kesitlerinkinden farkı |
| Audiobox üretim kalitesi, keyif, kullanışlılık | İnsan puanlarıyla eğitilmiş bir modelin tahmini puanları |
| Nota F1 | Verilen notaların kaçının kesitte doğru zamanda (50 ms) ve doğru perdede çalındığı |
| Nota istatistiklerinin benzerliği | Nota sayısı, perde aralığı gibi özetlerin dağılımının gerçek müziğinkiyle ne kadar üst üste bindiği (Yang ve Lerch 2020) |

## 2. Kendi ölçümlerimiz dinlemeyle uyuştu mu?

Sistem düzeyinde yalnızca 5 nokta olduğu için korelasyon hesaplanmadı; sıralamalar karşılaştırıldı.

**Uyuşanlar:**
- **Yalnızca stilden üreten sistemler:** v2b > zincir > sıfırdan sırası dinlemede ve FAD, KAD, KL-PaSST, Audiobox
  üretim kalitesi, keyif ve kullanışlılık ölçülerinde aynı.
- **Üretilen dört sistemin ses kalitesi:** Dinlemedeki kalite sırası (sesleştirici 3,57 > v2b 2,60 > zincir 1,97 >
  sıfırdan 1,67), Audiobox üretim kalitesi sırasıyla aynı (7,79 > 7,57 > 7,37 > 6,90). Dört sistemde aynı sıranın
  tesadüfen çıkma olasılığı 1/24 ≈ %4; zayıf bir kanıt.
- **Zincirin darboğazı:** Nota F1 ve dinleme birlikte, zincirin kaybının büyük kısmının bestecinin notalarından
  geldiğini gösteriyor. Sesleştirici notaları ses kodlayıcısının tavanında takip ediyor (0,510; tavan 0,507), zincir
  de bestecinin notalarını neredeyse aynı ölçüde izliyor (0,466).

**Uyuşmayanlar:**
- **Nota alan sistemler:** Sesleştirici dinlemede hem melodide (4,17) hem kalitede (3,57) v2b'nin (2,83 ve 2,60)
  önünde. Ama FAD-VGGish, FAD-CLAP, KAD ve KL-PaSST'nin dördünde de v2b'nin gerisinde; KAD'de zincirin bile gerisinde.
  Ayrışma yalnızca melodide değil, kalitede de var.
- **Gerçek müzik:** Audiobox üretim kalitesi sesleştiriciyi (7,79) gerçek müziğin (7,75) üstüne koyuyor. Dinleyici ise
  gerçeği 30 grubun 25'inde daha kaliteli buldu.
- **Nota istatistikleri:** Sıfırdan sistem dinlemede melodide en kötü (1,83), ama nota istatistiklerinin gerçek müziğe
  benzerliğinde (0,752) sesleştiricinin (0,708) üstünde.

**Sonuç:** Dağılım ölçüleri, yalnızca stilden üreten sistemleri dinleyiciyle aynı sıraladı; nota alan sistemleri
farklı sıraladı. Bu çalışmada melodi sorusunun cevabını yalnızca dinleme verebildi. "Bu ölçüler melodiyi ölçmüyor"
doğrudan gösterilmedi; gösterilen, sıralamaların ayrıştığı.

## 3. Ölçümlerin insan yargısıyla uyumu: literatür

| Çalışma | Ne yapmışlar | Bulgu | Bizim sonucumuzla ilişkisi |
|---|---|---|---|
| Huang ve ark. 2025, *Aligning Text-to-Music Evaluation with Human Preferences* (arXiv 2503.16669) | İnsan tercih verisi (MusicPrefs) üzerinde ölçümlerin sistem sıralamasıyla uyumu | FAD ile insan tercihi arasındaki sıra korelasyonu çok zayıf (Kendall τ = 0,14). Yazarlara göre FAD ve diğer bütün ölçüler müzikalite görevinde ciddi zorlanıyor; önerdikleri yeni ölçü (MAD) daha iyi (τ = 0,62, p = 0,07, yani o da anlamlılık sınırının üstünde). FAD-CLAP için de τ = 0,14 (p = 0,77; Tablo 2). Sıralama yalnızca yedi model üzerinden, bu yüzden p değerleri yüksek. | Uyumlu: Bizde de dağılım ölçüleri nota alan sistemleri dinleyiciden farklı sıraladı. |
| Gui ve ark. 2024, *Adapting Fréchet Audio Distance for Generative Music Evaluation* (ICASSP; arXiv 2311.01616) | FAD'yi farklı gömmelerle hesaplayıp dinleme puanlarıyla karşılaştırma | VGGish gömmesi hem müzikal hem akustik kaliteyle iyi uyuşmuyor; en iyileri CLAP tabanlı gömmeler. FAD örnek sayısına bağlı; daha çok örnekle değer düşüyor. Örnek sayısından bağımsız bir sürüm (FAD-∞) öneriyorlar. Kesin korelasyon değerleri yalnızca şekilde. | Bizde VGGish ve CLAP gömmeleri aynı sırayı verdi. Örnek sayısına bağlılık yüzünden FAD değerlerimiz başka makalelerinkiyle karşılaştırılamaz. |
| Grötschla ve ark. 2025, *Benchmarking Music Generation Models and Metrics via Human Preference Studies* (ICASSP; arXiv 2506.19085) | 12 model, 6.000 parça, yaklaşık 2.500 dinleyiciden 15.600 ikili karşılaştırma | İnsan tercihine en yakın ölçü, LAION-CLAP'in müzik ve AudioSet ile eğitilmiş sürümüyle hesaplanan FAD. Kesin korelasyon değerleri yalnızca şekilde. | Aynı checkpoint: Makale bu sürümü adıyla veriyor (music_audioset_epoch_15_esc_90.14); bizim FAD-CLAP'imiz de bunu kullanıyor. |
| Zhang ve ark. 2025, *From Aesthetics to Human Preferences* (arXiv 2504.21815) | Audiobox ve başka ölçülerin insan tercihleriyle uyumu | Audiobox puanlarının insan tercihiyle uyumu zayıf (Spearman ≈ 0,2). En iyisi kullanışlılık; üretim karmaşıklığı şans düzeyinde ya da negatif. Ölçüler arasında ciddi tutarsızlıklar var. | Uyumlu: Audiobox bizde gerçek müziği ayırt etmedi. Üretilen sistemlerin kalite sırasını tutması dört noktaya dayanıyor ve zayıf bir kanıt. |
| Kilgour ve ark. 2019, *Fréchet Audio Distance* (arXiv 1812.08466) | FAD'nin ilk önerildiği çalışma | FAD ses iyileştirme (bozulmuş sesi düzeltme) için geliştirildi ve orada insan değerlendirmesiyle iyi uyuştu. | Müzik üretimi farklı bir görev; sonraki çalışmalar (yukarıdakiler) burada uyumun zayıf olduğunu gösteriyor. |

**Bu tablodan çıkan:** Dağılım ölçülerinin, özellikle müzikalite ve melodi söz konusu olduğunda insan yargısıyla zayıf
uyuştuğu, birbirinden bağımsız birkaç büyük çalışmada gösterilmiş. Bizim gözlemimiz bu bulgularla uyumlu. Bu yüzden
bu çalışmada karar dinlemeye dayandırıldı ve nesnel ölçümler yalnızca raporlandı.

## 4. Konumuza en yakın çalışmalar

| Çalışma | Yaptıkları | Ölçümleri | Dinleme testi | Bizimle karşılaştırılabilir mi |
|---|---|---|---|---|
| Hawthorne ve ark. 2022, *Multi-instrument Music Synthesis with Spectrogram Diffusion* (ISMIR; arXiv 2206.05408) | Notalardan çok enstrümanlı ses üreten difüzyon modeli (açık yolun sesleştirme yarısı) | FAD (VGGish ve TRILL gömmeleri); üretilen sesten çıkarılan notaların doğruluğu: başlangıç ±50 ms, bitiş ve enstrüman da doğru olmalı | Yok | Sayılar karşılaştırılamaz. Onların nota ölçüsü daha katı (bitiş ve enstrüman şart), referansları gerçek MIDI. Bizim referansımız ise gerçek sesten çıkarılmış notalar. Yalnızca "nota koşullu sentezde üretilen sesin nota doğruluğu gerçek sesinkinin belirgin biçimde altında kalıyor" eğilimi ortak. |
| Maman ve ark. 2023, *Performance Conditioning for Diffusion-Based Multi-Instrument Music Synthesis* (arXiv 2309.12283) | Notalardan sentez; kayıt ortamı ve enstrüman tınısını da koşul olarak veriyorlar; yaklaşık 58 saat veri | FAD (VGGish, TRILL), nota F1 (başlangıç 50 ms + perde) | Yok; yazarlar ölçümlerin dinlemenin yerini tutamayacağını yazıyor | Nota F1 tanımı bizimkiyle aynı (perde + başlangıç 50 ms içinde); koşulsuz modelde %62, koşullu modelde %63. Ama veri (temiz performans kayıtları), referans notalar ve nota çıkarıcı farklı; sayı karşılaştırması yapılmamalı. (Makalede enstrüman da doğru olmalı denen ölçüde tablo %38, metin %36 diyor; bu küçük bir tutarsızlık ve bizi ilgilendirmiyor.) |
| Wu ve ark., *Music ControlNet* (TASLP 2024; arXiv 2311.07069) | Melodi, dinamik ve ritim kontrollü müzik üretimi | Melodi doğruluğu (her karede en güçlü perde sınıfının kontrolle aynı olma oranı), FAD-VGGish | arXiv sürümünde resmî dinleme testi yok (dergi sürümüne erişilemedi) | Melodi doğruluğu tanımı bizimkinden farklı: onlar bütün kareleri sayıyor, biz yalnızca iki tarafta da nota olan kareleri. Karşılaştırılamaz. |
| Yu ve ark. 2026, *MIDI-REPA* (arXiv 2610.20967) | Örtük hizalamanın kaynağı: difüzyon transformer'ın ara katmanını nota rulosuna hizalamak | FAD-CLAP, metin-ses uyumu (CLAP benzerliği), kavram kapsama puanı | Yok; melodi ya da nota ölçüsü de yok | Tasarım deneyinde hizalama FAD-CLAP'i yaklaşık %6 iyileştirmiş; verileri yaklaşık 3.161 saat (bizimkinin yaklaşık 15 katı). Bu bulguyu tekrarlayamıyoruz: bizde hizalamasız eş bir sistem yok (v2 ve v2b'nin ikisinde de hizalama var). |

## 5. Makalede ne denebilir, ne denemez

**Denebilir:**
- Dağılım ölçüleri bizim deneyimizde nota alan sistemleri dinleyiciden farklı sıraladı. Bu, ölçülerin müzikalite ile
  zayıf uyuştuğunu gösteren çalışmalarla (Huang 2025, Gui 2024, Zhang 2025) uyumlu.
- İncelediğimiz yakın çalışmaların (Hawthorne 2022, Maman 2023, Music ControlNet, MIDI-REPA) hiçbirinde, okunan
  sürümlerde, kör dinleme testi yok. MIDI-REPA'da melodi ya da nota ölçüsü de yok. Bu çalışma, açık ve örtük yolu aynı
  protokolde kör dinlemeyle karşılaştırıyor.
- FAD değerleri örnek sayısına, referans setine ve gömmeye bağlı olduğu için yalnızca tablo içinde karşılaştırılıyor.

**Denemez:**
- Bizim nota F1 değerlerimizin Hawthorne 2022 ya da Maman 2023'ünkilerle "benzer düzeyde" olduğu. Tanımlar ve referans
  notalar farklı.
- Bu çalışmanın "ilk" olduğu. Tarama dört yakın çalışmayla sınırlı; ancak "bildiğimiz kadarıyla" denebilir.
- v2b'nin sıfırdan sisteme üstünlüğünün hizalamadan geldiği. İki sistem arasında hizalama dışında da çok fark var
  (hazır ses kodlayıcısı, 48 kHz, farklı model türü).

## Kaynaklar

*Künyeler 8 Aralık 2026'da Crossref kayıtlarından ve arXiv sayfalarından doğrulandı.*

- Huang, Novack, Saito, Shi, Watanabe, Mitsufuji, Thickstun, Donahue (2025). Aligning Text-to-Music Evaluation with
  Human Preferences. Ön baskı, arXiv:2503.16669.
- Gui, Gamper, Braun, Emmanouilidou (2024). Adapting Frechet Audio Distance for Generative Music Evaluation. ICASSP
  2024. DOI 10.1109/ICASSP48485.2024.10446663.
- Grötschla, Solak, Lanzendörfer, Wattenhofer (2025). Benchmarking Music Generation Models and Metrics via Human
  Preference Studies. ICASSP 2025. DOI 10.1109/ICASSP49660.2025.10887745.
- Zhang, Liang, Phan, Wang, Benetos (2025). From Aesthetics to Human Preferences: Comparative Perspectives of Evaluating
  Text-to-Music Systems. IEEE MLSP 2025. DOI 10.1109/MLSP62443.2025.11204254.
- Kilgour, Zuluaga, Roblek, Sharifi (2019). Fréchet Audio Distance: A Reference-Free Metric for Evaluating Music
  Enhancement Algorithms. Interspeech 2019. DOI 10.21437/Interspeech.2019-2219.
- Hawthorne, Simon, Roberts, Zeghidour, Gardner, Manilow, Engel (2022). Multi-instrument Music Synthesis with
  Spectrogram Diffusion. ISMIR 2022. arXiv:2206.05408.
- Maman, Zeitler, Müller, Bermano (2023). Performance Conditioning for Diffusion-Based Multi-Instrument Music
  Synthesis. Ön baskı, arXiv:2309.12283. (Genişletilmiş dergi sürümü: Maman ve ark. 2025, IEEE/ACM TASLP 33, 68–81,
  DOI 10.1109/TASLP.2024.3507553.)
- Wu, Donahue, Watanabe, Bryan (2024). Music ControlNet: Multiple Time-Varying Controls for Music Generation. IEEE/ACM
  TASLP 32, 2692–2703. DOI 10.1109/TASLP.2024.3399026.
- Yu, Tsai, Yang (2026). MIDI-REPA: Improving Text-to-Music Generation with Symbolic Representation Alignment. Ön baskı,
  arXiv:2610.20967.
- Yang, Lerch (2020). On the Evaluation of Generative Models in Music. Neural Computing and Applications 32,
  4773–4784. DOI 10.1007/s00521-018-3849-7.
