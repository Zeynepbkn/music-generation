# Kapsamlı literatür taraması: açık zincir ile örtük hizalama karşılaştırılmış mı?

6 Aralık 2026. Önceki not: `iki_asamali_literatur_2026-12-06.md` (7 arama, sistematik değil).

**Bu tarama:**
- 8 genişletilmiş web araması.
- 4 kaynağın tam metni okundu: MIDI-REPA, YuE2, Score-Aware Training ve bir 2026 müzik üretimi monografisi.

**Hâlâ eksik olan:** Google Scholar ve Semantic Scholar'ın "atıf yapanlar" listeleri bu araçlarla okunamadı. Makaleden
önce elle kontrol edilmeli.

## 1. Ana bulgu: boşluk doğrulandı, iki kaynak açıkça söylüyor

**a) MIDI-REPA (Yu, Tsai, Yang, arXiv 2610.20967, 14 Ekim 2026) kendisi açık koşulla karşılaştırma yapmıyor.**
- Hiçbir tabloda nota rulosunu üretimde girdi olarak veren bir taban yok (ControlNet, birleştirme ya da iki aşamalı
  zincir).
- Girişte açık koşul için yalnızca şunu söylüyorlar: koşul verilince yardımcı oluyor, "ama koşul olmadan müzikalite
  düşüyor".
- Sınırlılıklar bölümünde: sembolik bilgi "bir çıktı ya da üretim anı koşulu olarak da kullanılabilir". Bu,
  **gelecek çalışma** olarak bırakılmış.
- **Dinleme testi yok** ("This study did not involve experiments with human participants").
- **Melodi ya da nota doğruluğu ölçülmemiş.** Kanıtları yalnızca FAD ve CLAP.

→ Bizim çalışma, MIDI-REPA'nın gelecek çalışma olarak bıraktığı soruyu dinleme testiyle cevaplıyor.

**b) Müzik üretimi monografisi (Modrzejewski, Kurkowska, Herremans, arXiv 2610.38252, Ekim 2026), §30:**
- Müziğe yapı ve kontrol eklemenin beş yolunu listeliyor: eğitimde koşul dalı, adaptörler, ince ayar, açık planlar,
  üretim anı yöntemleri.
- Sonra şunu söylüyor: "The five routes have not been compared under one protocol." (Bu beş yol tek bir protokolde
  karşılaştırılmadı.)

→ "Karşılaştırılmamış" iddiası artık yalnızca bizim taramamıza değil, güncel bir derleme çalışmasının açık ifadesine de
dayanıyor.

## 2. İlgili ama farklı soruları cevaplayan çalışmalar

| Çalışma | Ne karşılaştırıyor | Bizden farkı |
|---|---|---|
| **YuE2** (Yuan ve ark., arXiv 2609.33757, Eylül 2026) | Aynı checkpoint'le notayla planlamalı (ABC partisyon) ve planlamasız üretim. Uzman A/B tercihinde genel kalite %49,3'e %34,6 (p = 0,0070); melodi %44,0'a %29,5 planlama lehine | Açık plan ile **plan yok** karşılaştırması; örtük hizalamaya karşı değil. Veri ~346.000 saat. Sayılar özetten; PDF'ten teyit edilecek |
| **Score-Aware Training** (Cheng ve ark., arXiv 2606.07387) | CLAP ve MuQ ile REPA, CLAP skoruyla veri seçimi | **Nota bilgisi hiç yok;** "score" CLAP uyum skoru demek. Bizimle ilgisi yok |
| Seed-Music (2024) | Üç ara temsil (ses token'ı, sembolik, vokoder latent'i) | Sayısal kontrollü karşılaştırma yok |
| JASCO (2024), Music ControlNet (2024) | Melodi ve akorların açık koşul olarak verilmesi | Örtük hizalamayla karşılaştırma yok |
| Birleşik nota/MIDI/ses modeli (arXiv 2505.12863) | Zincir ile doğrudan yol; nesnel ölçümler | Dinleme yok; örtük hizalama yok |

## 3. Tasarımı etkileyen bulgular

**3.1 MIDI-REPA'nın tarifi bizim v2'den farklı:**

| | MIDI-REPA (yayımlanmış) | Bizim hibrit v2 |
|---|---|---|
| Kayıp | Negatif kosinüs benzerliği | BCE |
| Hedef | İkili (0/1) rulo | Yumuşak Basic Pitch rulosu |
| Katman | 12 bloğun 3.'sü (L2), erken | 16 bloğun 4.'sü |
| Projektör | Tek katmanlı zamansal evrişim | 2 katmanlı MLP |
| Ağırlık | λ = 0,5 | 0,5 |
| Nota çıkarıcı | MuScriptor en iyi; Basic Pitch ruloyla FAD tabandan biraz kötü (0,5363'e 0,5275) | Basic Pitch |
| Veri | 49.034 parça, ~3.161 saat | 3.001 parça, 202,6 saat (~1/15'i) |

→ Bizim v2, MIDI-REPA'nın "benzeri", birebir uygulaması değil. Makalede "MIDI-REPA ile karşılaştırdık" denirse hakem
tarifin farklı olduğunu görür.

**3.2 Zincirin bilinen zayıflığı, "exposure bias" (maruz kalma yanlılığı):**
- Monografi (§25–26): planlayıcı–seslendirici sistemlerinde seslendirici eğitimde temiz planlar görür, üretimde ise
  planlayıcının kusurlu planlarını alır. Bu durumda "a renderer trained without regard to this exposure bias
  degrades" (bu yanlılık gözetilmeden eğitilen seslendirici bozulur).
- Önerilen çare: seslendiriciyi kusurlu planlarla da eğitmek (Dai ve ark., 2026; Li ve ark., 2026).
- Bizim sesleştirici yalnızca gerçek rulolarla eğitildi; bu çare uygulanmadı.
- **Ama** bizim piyano kontrolü, bestecinin notalarının seslendirilmeden önce de zayıf olduğunu gösteriyor (2,40'a karşı
  4,00). Exposure bias, zincirin geride kalmasının tek açıklaması olamaz.

**3.3 Değerlendirme standardı (monografi §37–40):**
- **FAD insan tercihleriyle zayıf korelasyon gösteriyor.** Dinleme ana ölçü kalmalı.
- **MAD** (MERT gömmeleri üzerinde MAUVE) dinleyicilerle daha uyumlu. Eklenebilir.
- Dağılım ölçülerinde kullanılan gömme modeli, referans seti ve kesit sayısı yazılmalı.
- **Asgari dinleme protokolü (9 madde):**
  1. seed'lerin sabitlenmesi;
  2. dinleyici sayısı, nasıl bulunduğu ve müzik eğitimi;
  3. rastgele sıralama;
  4. sistem başına birden çok örnek;
  5. sistemler arası fark için **güven aralığı**;
  6. dinleyici etkileri;
  7. çoklu karşılaştırma düzeltmesi;
  8. çalma koşulları (kulaklık vb.);
  9. **bağımsız doğrulama** ("never the judge's score alone").
- MUSHRA ortak bir referans gerektirir; serbest üretimde böyle bir referans yok. Serbest üretim için çift
  karşılaştırma (A/B tercih) öneriliyor.

## 4. Sonuç

- "Açık zincir ile örtük hizalama aynı koşullarda, dinleme testiyle karşılaştırılmamış" iddiası güçlendi. MIDI-REPA'nın
  kendisi bunu gelecek çalışma olarak bırakıyor, bir derleme de bu tür yolların tek protokolde karşılaştırılmadığını
  söylüyor.
- Tasarım için iki uyarı:
  1. Örtük hizalama tarafı yayımlanmış MIDI-REPA tarifine uymalı ya da adı farklı konmalı.
  2. Zincirin exposure bias'ı ya giderilmeli ya da sınırlılık olarak yazılmalı.

## Kaynaklar

- Yu, Tsai, Yang (2026). MIDI-REPA. https://arxiv.org/abs/2610.20967
- Modrzejewski, Kurkowska, Herremans (2026). A Tutorial on Generative Models for Music Audio.
  https://arxiv.org/html/2610.38252v1
- Yuan ve ark. (2026). YuE2. https://arxiv.org/abs/2609.33757
- Cheng, Huang, Tan (2026). Making the Most of Limited Data: Score-Aware Training for Text-to-Music Generation.
  https://arxiv.org/html/2606.07387v1
- Seed-Music (2024). https://arxiv.org/pdf/2409.09214
- JASCO (2024). https://arxiv.org/abs/2406.10970
- Music ControlNet (2024). https://arxiv.org/pdf/2311.07069
- Unified Cross-modal Translation (2025). https://arxiv.org/pdf/2505.12863
- CPR piyano seslendirme (2026). https://arxiv.org/pdf/2609.18216
- Reproducible Subjective Evaluation (2022). https://arxiv.org/pdf/2203.04444
