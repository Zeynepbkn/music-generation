# İki aşamalı (nota → ses) yaklaşım: literatür taraması

6 Aralık 2026. Önceki not: `az_veriyle_sifirdan_literatur_2026-12-03.md`.

**Soru:** Bizim yaptığımız gibi önce nota, sonra ses üreten sistemler denenmiş mi? Yapmayı düşündüğümüz deneyler (AS1–AS3) mantıklı mı?

**Kapsam:** Web taraması, 7 arama. Sistematik bir tarama değil; makaleye girmeden önce IEEE Xplore / ISMIR arşivinde kontrol edilmeli.

## 1. Nota koşullu sesleştirici (bizim Aşama 1): doğrudan öncülleri var

| Çalışma | Ne yapıyor | Bize benzerliği |
|---|---|---|
| Wave2Midi2Wave (Hawthorne ve ark., ICLR 2019) | Transkripsiyon → MIDI → ses, piyano | İki aşamalı ayrıştırmanın klasik örneği |
| Spectrogram Diffusion (Hawthorne ve ark., ISMIR 2022) | MIDI → spektrogram difüzyonu, çok enstrüman | Nota → ses difüzyonu |
| **Maman, Zeitler, Müller, Bermano (IEEE TASLP 2025, DOI 10.1109/TASLP.2024.3507553)** | Gerçek, düzenlenmemiş kayıtlarla eğitilmiş difüzyon sentezleyici; nota etiketleri **otomatik transkripsiyondan** | **En yakın dergi karşılığı:** biz de Basic Pitch transkripsiyonuyla etiketledik |
| MIAO (Scientific Reports 2025, DOI 10.1038/s41598-025-17410-6) | MIDI → ses, kontrastif öğrenme + MIDI koşullu modelleme | Dergi kaynağı, MIDI → ses |
| MIDI-VALLE (ISMIR 2025) | İfadeli MIDI → ses, codec dil modeli | İki aşamalı düzenin standart olduğunu söylüyor |

**Sonuç:** AS1 literatürde sağlam bir zemine oturuyor. Transkripsiyon etiketleriyle eğitim Maman ve ark. ile aynı fikir.

**Dikkat:** MIDI-VALLE'nin bir değerlendirmesi, MIDI'den ses üretmenin sıfırdan müzik üretmekten **daha kolay bir görev** olduğunu not ediyor. Bu, bizim AS1'in neden kolay geçtiğini de açıklıyor: sesleştirici gerçek notalarla bir üst sınır gösteriyor.

## 2. Notayı da model yazınca (bizim Aşama 2 / zincir)

| Çalışma | Bulgu |
|---|---|
| Seed-Music (ByteDance, arXiv 2409.09214, 2024) | Üç ara temsil deniyor: ses token'ı, **sembolik (lead sheet) token**, vokoder latent'i. Sembolik yol yorumlanabilir ve düzenlenebilir, ama ayrı bir sesleştiriciye bağımlı. Sayısal karşılaştırma yok |
| PiCoGen (arXiv 2407.20883, 2024) | Lead sheet ara katmanlı iki aşamalı piyano üretimi |
| Birleşik nota/MIDI/ses modeli (arXiv 2505.12863, 2025) | Zincir yolu nota doğruluğunda (F1) daha iyi, ses kalitesinde (FAD) daha kötü. **İlk aşamanın hataları belirgin kusurlara (ör. uyumsuzluk) yol açıyor** |
| MelNet (arXiv 1906.01083) | Aynı piyano verisinde uçtan uca MelNet, Wave2Midi2Wave'e %62,3 tercih edildi (aleyhte bulgu, PLAN.md'de de kayıtlı) |
| Whole-song hierarchical (arXiv 2405.09901, 2024) | Sembolik tarafta hiyerarşik rulo difüzyonu uzun yapıyı iyileştiriyor (yalnızca sembolik) |

**Sonuç:** "Darboğaz ilk aşama (besteci)" bulgumuz literatürle uyumlu: 2505.12863 de ilk aşamadaki hataların zincirin sonucunu bozduğunu gösteriyor.

## 3. Sembolik bilgiyi zincir yerine "içeriden" vermek

| Çalışma | Bulgu |
|---|---|
| **MIDI-REPA** (Yu, Tsai, Yang, arXiv 2610.20967, 2026) | Transkripsiyondan gelen MIDI ile 122M'lik flow-matching DiT'in iç temsilleri hizalanıyor; tek RTX 3090, ~31 saat. **Bizim hibrit v2 ile neredeyse aynı kurulum** |
| Music ControlNet (Wu ve ark., IEEE/ACM TASLP 2024, DOI 10.1109/TASLP.2024.3399026) | Melodi (kroma), dinamik ve ritim koşulları; MusicGen'e göre melodiye %49 daha sadık |
| Melodi ControlNet'li DiT (arXiv 2410.05151) | Melodiyi dışarıdan koşul olarak veriyor |

## 4. Bulunamayan: boşluk

- **Aynı veriyle, kör dinlemeyle, açık zincir (besteci → sesleştirici) ile nota katmanı olmayan sistemleri karşılaştıran** bir çalışma bulunamadı. Özellikle az veri koşulunda.
- **Açık zincir ile iç hizalamayı (REPA)** aynı gövde, aynı VAE ve aynı veriyle karşılaştıran bir çalışma bulunamadı.

## 5. Deneylerimiz mantıklı mı?

| Soru | Durum | Literatüre göre |
|---|---|---|
| AS1: Nota koşullu sesleştirici yalnızca stilden üretimden iyi mi? | Yapıldı, geçti | Mantıklı; Maman ve ark. ile aynı çizgi. Üst sınır olduğu açıkça yazılmalı |
| AS2: Açık zincir, iç hizalamalı (MIDI-REPA) modelden iyi mi? | Yapıldı, kaldı | **Literatürde boşluk olan karşılaştırma.** Zincir ile hibrit v2 arasında yalnızca sembolik bilginin veriliş şekli farklı |
| AS3: Zincir, nota katmanı olmayan tamamen sıfırdan sistemden iyi mi? | Önerildi, yapılmadı | Mantıklı ama karışan değişkenler var: hazır VAE, model boyutu, örnekleme hızı. Sonuç sistem düzeyinde yorumlanmalı |

**Önerilen çerçeve:** "Az veride sembolik bilgi: açık zincir mi, iç hizalama mı?" Bizim sonuçlar:
- Gerçek notalarla açık yol en iyi (AS1).
- Notaları model yazınca iç hizalama daha iyi (AS2).
- Fark besteciden geliyor (piyano kontrolü).

## Kaynaklar

- Maman, Zeitler, Müller, Bermano (2025). Multi-Aspect Conditioning for Diffusion-Based Music Synthesis. IEEE TASLP 33. https://benadar293.github.io/multi-aspect-conditioning/ · https://audiolabs-erlangen.com/content/05_fau/professor/00_mueller/03_publications/2025_MamanZMB_DiffusionMusic_TASLP_ePrint.pdf
- Hawthorne ve ark. (2022). Multi-instrument Music Synthesis with Spectrogram Diffusion. ISMIR. https://arxiv.org/pdf/2206.05408
- MIAO (2025). Scientific Reports. https://www.nature.com/articles/s41598-025-17410-6
- MIDI-VALLE (2025). ISMIR. https://arxiv.org/pdf/2507.08530
- Seed-Music (2024). https://arxiv.org/html/2409.09214v1
- PiCoGen (2024). https://arxiv.org/pdf/2407.20883
- Unified Cross-modal Translation of Score Images, Symbolic Music, and Performance Audio (2025). https://arxiv.org/pdf/2505.12863
- Whole-Song Hierarchical Generation (2024). https://arxiv.org/pdf/2405.09901
- Yu, Tsai, Yang (2026). MIDI-REPA. https://arxiv.org/pdf/2610.20967
- Wu, Donahue, Watanabe, Bryan (2024). Music ControlNet. IEEE/ACM TASLP 32, 2692–2703. https://arxiv.org/pdf/2311.07069
- Editing Music with Melody and Text (2024). https://arxiv.org/abs/2410.05151
- MelNet (2019). https://arxiv.org/abs/1906.01083
