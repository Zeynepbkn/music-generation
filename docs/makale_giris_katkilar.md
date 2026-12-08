# Giriş ve Katkılar (taslak)

*6 Aralık 2026. Ana soru kullanıcıyla birlikte kesinleştirildi. Sayıların kaynakları: `docs/makale_deneyler.md`
§4.17, §4.19, §4.21. Doğrulama deneyinin ön kaydı: `experiments/acik_ortuk_karsilastirma/on_kayit_karar_kurali.md`.
Literatür notları: `docs/iki_asamali_literatur_2026-12-06.md`, `docs/literatur_olcumler_2026-12-08.md`.*

*Doğrulama deneyinin sonuçları 8 Aralık 2026'da eklendi (`docs/makale_deneyler.md` §4.22). Kaynaklar 8 Aralık 2026'da kontrol edildi
(liste sonunda).*

**Önerilen başlık:** Az Veride Melodi İçin Sembolik Bilgi: Açık Zincir mi, Örtük Hizalama mı?

---

## 1. Giriş

Derin öğrenmeyle müzik üretimi son yıllarda ses kalitesinde ve stile uyumda büyük ilerleme kaydetti. Ancak bu
ilerlemenin önemli bir kısmı, on binlerce saatlik eğitim verisine ve çok sayıda GPU'ya dayanıyor. Akademik ve bireysel
ölçekte, birkaç yüz saatlik veriyle ve tek bir tüketici GPU'suyla sıfırdan eğitilen modellerde ise başka bir sorun öne
çıkıyor: üretilen ses gerçekçi bir tınıya sahip olsa bile, içinde takip edilebilir bir melodi çoğu zaman bulunmuyor.

Bu çalışmanın çıkış noktası da bu gözlem oldu. 3.001 parçalık (202,6 saat, 10 stil) enstrümantal müzik verisiyle,
hiçbir hazır bileşen kullanmadan sıfırdan eğittiğimiz sistemde (VQ-VAE, Transformer, flow matching renderer ve GAN ile
eğitilmiş Vocos vokoderi) melodi neredeyse hiç duyulmadı. Kör dinlemelerde bu sistemin kesitleri melodide 5 üzerinden
1,65 ile 2,15 arasında puan aldı (dört dinleme). Son test setinde 1,83 aldı; gerçek müzik ise 4,77 aldı.

Literatürde az veride melodi elde etmek için öne çıkan çözüm, modele sembolik (nota) bilgi vermektir. Bunun iki farklı
yolu vardır:

- **Açık zincir:** Üretim, sembolik bir ara katmana ayrılır: önce notalar, sonra ses. Wave2Midi2Wave (Hawthorne ve ark.,
  2019) piyano müziğini bu şekilde ayrıştırmış; spektrogram difüzyonu (Hawthorne ve ark., 2022) ve Maman ve ark.
  (2025) nota koşullu sentezi çok enstrümanlı ve gerçek kayıtlara genişletmiştir. Maman ve ark., nota etiketlerini
  düzenlenmemiş kayıtlardan otomatik transkripsiyonla elde ederek temiz MIDI–ses çiftlerine duyulan ihtiyacı ortadan
  kaldırmıştır. Seed-Music (Bai ve ark., 2024) gibi büyük ölçekli sistemler de sembolik ara temsilleri seçeneklerden
  biri olarak kullanmaktadır. Music ControlNet (Wu ve ark., 2024) ise ayrı bir sembolik aşama kurmadan, sesten
  çıkarılan melodi eğrisini üretim sırasında koşul olarak verir; bu da bilginin üretimde açıkça verildiği bir
  biçimdir.
- **Örtük hizalama:** Sembolik bilgi üretimde verilmez; eğitim sırasında modelin iç temsillerine öğretilir. MIDI-REPA
  (Yu ve ark., 2026), transkripsiyondan elde edilen MIDI ile bir difüzyon transformer'ının ara katmanlarını
  hizalayarak, üretimde hiçbir sembolik girdi gerektirmeden müzikal yapıyı iyileştirmeyi hedefler.

İki yolun da güçlü ve zayıf yanları vardır. Açık zincirde melodi doğrudan notalardan gelir, ancak ilk aşamanın
hataları sonraki aşamaya taşınır. Nota görüntüsü, sembolik müzik ve sesi birlikte modelleyen bir çalışmada (Jung ve
ark., 2026) zincir yolu nota doğruluğunda üstün, ses kalitesinde ise geride kalmıştır. Aynı piyano verisinde uçtan uca
bir model (MelNet; Vasquez ve Lewis, 2019) dinleyiciler tarafından Wave2Midi2Wave'e tercih edilmiştir (%62,3). Örtük hizalama bu hata birikiminden kaçınır, ancak melodiyi yine
modelin kendisinin keşfetmesine bırakır.

Bildiğimiz kadarıyla bu iki yolu aynı veriyle, aynı model gövdesiyle ve aynı ses kodlayıcısıyla kurup kör dinleme
testiyle karşılaştıran bir çalışma yoktur. Bu çalışmanın ana sorusu budur:

> **Az veride nota bilgisini modele vermenin iki yolu var: üretimde açıkça (zincir) ve eğitimde içeriden (örtük
> hizalama, MIDI-REPA). Hangisi daha iyi melodi veriyor?**

Bu soruyu iki araştırma sorusuna ayırıyoruz:
- **AS1:** Doğru notalar üretimde açıkça verildiğinde, nota koşullu bir sesleştirici örtük hizalamadan daha iyi melodi
  üretir mi? Bu, açık yolun üst sınırını ölçer.
- **AS2:** Notaları da bir model yazdığında, tam zincir örtük hizalamadan daha iyi melodi üretir mi?

Soruları yanıtlamak için üç model kurduk. Üçü de yaklaşık 120M parametrelik bir difüzyon transformer (DiT) ve aynı
3.001 parçayla rastgele başlangıçtan, her biri yaklaşık 24 saatlik bütçeyle (136–142 bin adım) eğitildi. Sesi üreten
iki model, aynı donmuş ses VAE'sinin (ACE-Step 1.5) gizil uzayında çalışıyor:
1. **Örtük hizalama:** Yalnızca stilden ses üreten DiT. Eğitimde bir ara katmanı, Basic Pitch (Bittner ve ark., 2022)
   ile çıkarılan nota rulosuna hizalanır (MIDI-REPA).
2. **Sesleştirici:** Her karede o anda çalan notaları girdi olarak alıp sese çeviren DiT.
3. **Besteci:** Stilden nota rulosu (88 tuş × zaman) üreten bir DiT. Sesleştiriciyle birleşince açık zinciri
   oluşturur.

Deneyler iki aşamada yapıldı. İlk ön kayıtlı deneylerde, sesleştirici gerçek notalarla örtük hizalamayı melodide
açık farkla geçti (3,95'e karşı 2,20). Notaları besteci yazdığında ise sıralama tersine döndü (2,00'ye karşı 3,25).
Bu deneylerin incelenmesinde sonucu etkileyebilecek sorunlar bulduk:
- örtük hizalama modelinin nota hedefinde bir zaman kayması;
- bir dinlemede körlemenin bozulması;
- farklı dinleme sayfalarında aynı kesitlerin farklı puan alması (bağlam etkisi).

Bu sorunları düzelterek, bütün sistemleri tek bir kör dinleme sayfasında, daha önce hiç kullanılmamış test setinde ve
önceden kayıtlı karar kurallarıyla yeniden karşılaştırdık. Literatürde kullanılan nesnel ölçümleri (FAD, KAD,
KL-PaSST, Audiobox Aesthetics, nota F1 ve nota istatistikleri) de aynı test setinde hesapladık.

Doğrulama deneyi iki sonucu da korudu: 30 grup, tek dinleyici, Holm düzeltmeli Wilcoxon.
- **AS1'de açık yol öndeydi.** Gerçek notalarla çalışan sesleştirici, örtük hizalamayı melodide geçti: 4,17'ye karşı
  2,83, fark +1,33 (%95 güven aralığı [0,87, 1,77]), Holm p = 0,0002.
- **AS2'de örtük hizalama öndeydi.** Tam zincir örtük hizalamanın gerisinde kaldı: 2,13'e karşı 2,83, fark −0,70
  (%95 güven aralığı [−1,17, −0,17]), Holm p = 0,017.
- **Neden ayrıştılar:** Nesnel ölçümler ve dinleme, ayrışmanın büyük kısmının besteciden geldiğini gösteriyor.
  - Sesleştirici verilen notaları ses kodlayıcısının tavanında takip ediyor: nota F1 0,510, tavan 0,507.
  - Zincir de bestecinin notalarını neredeyse aynı ölçüde izliyor (0,466). Aynı sesleştirici bestecinin notalarıyla
    melodide 4,17'den 2,13'e düştü. Ses kalitesi de düştü (Audiobox üretim kalitesi 7,79'dan 7,37'ye), yani kusurlu notalar
    seslendirmeyi de etkiliyor.
- **Ölçümler ile dinleme ayrışıyor:** FAD ve KAD gibi dağılım ölçüleri, yalnızca stilden üreten sistemleri dinleyiciyle
  aynı sıraladı. Nota alan sesleştiriciyi ise hem melodide hem kalitede dinleyiciden farklı sıraladı. Bu çalışmada
  melodi sorusunun cevabını yalnızca dinleme verebildi.
- **Sonuç:** Az veride, üretim sırasında nota girdisi yoksa örtük hizalama, bu tasarımdaki açık zincirden daha iyi
  melodi veriyor. Açık yolun yüksek tavanı ancak daha güçlü bir sembolik besteciyle kullanılabilir.

## 2. Katkılar

1. **Kontrollü karşılaştırma.** Az veri koşulunda nota bilgisini vermenin iki yolunu, açık zinciri ve örtük hizalamayı
   (MIDI-REPA), aynı veri, aynı boyutta DiT, aynı ses kodlayıcısı, aynı nota ruloları, eşit eğitim bütçesi (model
   başına yaklaşık 24 saat) ve aynı örnekleme ayarlarıyla kurup tek bir kör dinleme testinde karşılaştırıyoruz. Bildiğimiz kadarıyla bu iki yaklaşım
   daha önce bu koşullarda karşılaştırılmamıştır.

2. **Transkripsiyon etiketleriyle sıfırdan eğitilmiş nota koşullu sesleştirici.** Miks kayıtlardan otomatik
   transkripsiyonla elde edilen yumuşak nota rulolarıyla, rastgele başlangıçtan eğitilen 120M parametrelik bir
   sesleştirici sunuyoruz. İlk deneylerde sesleştiricinin nota takibi, ses kodlayıcısının kendi tavanına eşit çıktı
   (kare F1 0,750; tavan 0,749). Test setinde de aynı durum görüldü: nota F1 0,510, tavan 0,507. Sesleştirici
   gerçek notalarla kör dinlemede melodide 4,17 aldı; bu, sistemler arasında gerçek müziğe (4,77) en yakın sonuçtu.

3. **Darboğazın ayrıştırılması.** Zincirin performansını, notaları sesleştirici olmadan dinleten bir teşhis testiyle
   bileşenlerine ayırıyoruz. İlk deneylerde bestecinin notaları gerçek notalardan belirgin biçimde düşük puan aldı
   (2,40'a karşı 4,00, p = 0,0014). Test setinde aynı sesleştirici, bestecinin notalarını alınca melodide 4,17'den
   2,13'e düştü (30 grubun 27'sinde düşük). Bu sırada notaları neredeyse aynı doğrulukla izlemeye devam etti (nota F1
   0,466). Bu, açık yolun başarısının sembolik bestecinin kalitesine bağlı olduğunu gösteriyor.

4. **Düzeltilmiş doğrulama tekrarı ve şeffaf protokol.** Her deneyin karar kuralı eğitimden önce yazıldı ve SHA-256
   özetiyle sabitlendi. İlk deneylerde bulunan sorunları (nota hedefindeki zaman kayması, bozulan körleme, bağlam
   etkisi) açıkça raporluyor ve düzeltilmiş bir tekrarla, hiç kullanılmamış test setinde sınıyoruz. İlk ve tekrar
   deneylerinin sonuçları birlikte raporlanmaktadır.

5. **Nesnel ölçümlerle dinleyicinin karşılaştırılması ve tekrarlanabilirlik.** Bütün sistemler, literatürde
   kullanılan nesnel ölçümlerle aynı test setinde ölçülmekte ve bu ölçümlerin sıralaması dinleyicininkiyle
   karşılaştırılmaktadır. Dağılım ölçüleri nota alan sistemleri dinleyiciden farklı sıraladı. Kod, ayar dosyaları, eğitim eğrileri ve dinleme puanları
   paylaşılmaktadır. Sistemler tek bir 16 GB tüketici GPU'sunda (RTX 5060 Ti) eğitilmiş ve çalıştırılmıştır.

---

## Kaynaklar (giriş bölümünde anılanlar)

*Künyeler 8 Aralık 2026'da Crossref kayıtlarından, arXiv sayfalarından ve ISMIR 2022 bildiri listesinden doğrulandı.
[doğrulanamadı] işaretliler için yayıncı kaydına erişilemedi; bilinen künye yazıldı.*

- Hawthorne, Stasyuk, Roberts, Simon, Huang, Dieleman, Elsen, Engel, Eck (2019). Enabling Factorized Piano Music
  Modeling and Generation with the MAESTRO Dataset. ICLR. arXiv:1810.12247. [ICLR doğrulanamadı; yazarlar arXiv'den doğrulandı]
- Hawthorne, Simon, Roberts, Zeghidour, Gardner, Manilow, Engel (2022). Multi-instrument Music Synthesis with
  Spectrogram Diffusion. ISMIR. arXiv:2206.05408.
- Maman, Zeitler, Müller, Bermano (2025). Multi-Aspect Conditioning for Diffusion-Based Music Synthesis: Enhancing
  Realism and Acoustic Control. IEEE/ACM Transactions on Audio, Speech, and Language Processing 33, 68–81.
  DOI 10.1109/TASLP.2024.3507553.
- Bai ve ark. (2024). Seed-Music: A Unified Framework for High Quality and Controlled Music Generation. Teknik rapor,
  arXiv:2409.09214. (38 yazar, soyadına göre alfabetik sıralı; ilk yazar Ye Bai.)
- Wu, Donahue, Watanabe, Bryan (2024). Music ControlNet: Multiple Time-Varying Controls for Music Generation. IEEE/ACM
  Transactions on Audio, Speech, and Language Processing 32, 2692–2703. DOI 10.1109/TASLP.2024.3399026.
- Yu, Tsai, Yang (2026). MIDI-REPA: Improving Text-to-Music Generation with Symbolic Representation Alignment. Ön baskı,
  arXiv:2610.20967 (ICASSP 2027'ye gönderilmiş; henüz yayımlanmamış).
- Jung, Kim, Lee, Cho, Soh, Bukey, Donahue, Jeong (2026). U-MusT: A Unified Framework for Cross-Modal Translation of
  Score Images, Symbolic Music, and Performance Audio. IEEE Transactions on Audio, Speech and Language Processing 34,
  1876–1891. DOI 10.1109/TASLPRO.2025.3648794. (arXiv:2505.12863)
- Vasquez, Lewis (2019). MelNet: A Generative Model for Audio in the Frequency Domain. Ön baskı, arXiv:1906.01083.
- Bittner, Bosch, Rubinstein, Meseguer-Brocal, Ewert (2022). A Lightweight Instrument-Agnostic Model for Polyphonic Note
  Transcription and Multipitch Estimation. ICASSP 2022. DOI 10.1109/ICASSP43922.2022.9746549.
- Yang, Lerch (2020). On the Evaluation of Generative Models in Music. Neural Computing and Applications 32,
  4773–4784. DOI 10.1007/s00521-018-3849-7. (Çevrimiçi yayın 2018, basılı cilt 2020.)
- Peebles, Xie (2023). Scalable Diffusion Models with Transformers. ICCV, 4172–4182. DOI 10.1109/ICCV51070.2023.00387.
- Liu, Gong, Liu (2023). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. ICLR.
  arXiv:2209.03003. [doğrulanamadı: ICLR]
