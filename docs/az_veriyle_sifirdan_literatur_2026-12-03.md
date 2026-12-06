# Az veriyle sıfırdan müzik üretimi: literatür ve deneylerimizin eksikleri

3 Aralık 2026. Önceki notların devamı: `melodik_uretim_literatur_2026-11-19.md`, `ses_sentezi_literatur_2026-12-01.md`.

**Soru:** Az veriyle sıfırdan eğitilen modeller anlaşılır melodiyi nasıl elde ediyor? Bizim deneylerimiz nerede eksik kaldı?

## 1. Dergi literatürü hakkında

- **Elsevier ve Springer dergileri:** ESWA'da (Expert Systems with Applications) ve Springer dergilerinde (Neural Computing and Applications, EURASIP JASMP) bu konudaki yayınlar çoğunlukla iki türde:
  - **Sembolik (MIDI) üretim.** Örnek: BandCondiNet, ESWA 2025.
  - **Derleme makaleleri.** Örnekler: Civit-Masot ve diğ., ESWA 2022; Wang ve diğ., NCA 2024.
- **Ses düzeyinde sıfırdan eğitim:** Bu tür çalışmalar daha çok arXiv'de, ICASSP/ISMIR gibi konferanslarda ve IEEE/ACM TASLP gibi dergilerde yayımlanıyor.
- **Bizim için önemli olan:** Dergi makalelerinde melodiyi anlaşılır yapan yöntem neredeyse her zaman sembolik katman. Önce notalar üretiliyor, ses sonra.

## 2. Bizim ölçeğimize en yakın çalışma: SSM ile metinden müzik (Lee ve diğ., 2026)

- **Kaynak:** arXiv 2601.14786, TASLP'ye gönderilmiş ön baskı.

**Neyi sıfırdan eğitip neyi hazır aldılar?**
- Ses kodlayıcı (DAC) ve metin kodlayıcı (Flan-T5) hazır alınmış.
- Yalnızca üretici sıfırdan eğitilmiş (281M, Mamba-2/SiMBA).
- Bu, hibrit kurulumumuzla aynı mantık.

**Veri:**
- Jamendo'dan **54.894 farklı parça**. Her parçadan tek bir 30 sn kesit alınmış; toplam 457 saat.
- Her kesit için zengin metin açıklaması var (LP-MusicCaps).

**Eğitim:**
- Etkin batch 128 kesit (4 × 32 birikim), 100.000 adım, tek RTX 3090.
- Transformer tabanının "tutarlı ve duyulabilir müzik üretmesi" için 400.000 adım gerekmiş.

**Sonuç:**
- 20 dinleyici, 1–5 ölçek.
- Tutarlılık (melodi, ritim, yapı): MusicGen-small 3,73; SSM 3,37; Transformer (100k adım) 2,40.
- MusicGen-small'un verisi yaklaşık 20.000 saat. Bu model verinin %2'siyle ona yaklaşmış.

**Bizimle karşılaştırma:**

| | Lee ve diğ. 2026 | Hibrit v2 |
|---|---|---|
| Saat | 457 | 202,6 |
| **Farklı parça** | **54.894** | **3.001** (18 kat az) |
| Koşul | Zengin metin açıklaması | 10 stil etiketi |
| Görülen kesit (batch × adım) | ~12,8M | ~2,4M (5 kat az) |
| Üretici | 281M SSM, iki aşama | 120,7M DiT, tek aşama |
| Dinleyici | 20 | 1 |

**Çıkarım (ölçülmedi, literatürden):** Toplam saatten çok **farklı parça sayısı** önemli olabilir. Melodi kalıpları farklı şarkılardan öğrenilir; aynı şarkının uzun süresi bu çeşitliliği vermez.

## 3. Kalibrasyon: MusicLDM (Chen ve diğ., 2023)

- **Kurulum:**
  - Veri: 455,6 saat, 9.000 parça.
  - VAE, HiFi-GAN ve CLAP müzik verisiyle yeniden eğitilmiş.
  - Difüzyon modeli AudioLDM mimarisinde.
- **Augmentation, beat-senkron mixup:**
  - Beat Transformer ile tempo ve vuruş haritası çıkarılıyor.
  - Aynı tempo grubundaki iki parça vuruşta hizalanıp karıştırılıyor (λ ~ Beta(5,5)).
  - Bu, ses üzerinde (BAM) ya da gizil uzayda (BLM) yapılabiliyor.
- **Etkisi:**
  - Kopyalama belirgin azalmış (SIM@95: 0,047 → 0,020).
  - Kalite ölçülerinde küçük ve karışık değişiklikler var.
- **Dinleme:** Musicality 2,07–2,19. Ölçek metinde açık değil, büyük ihtimalle 1–5. Yani 455 saatle yayımlanmış bir model de "müzikalite"de 2 civarında kalmış. Bizim 2,55'imiz bu aralıkla uyumlu, ama ölçekler ve dinleyiciler farklı olduğu için doğrudan karşılaştırılamaz.

## 4. Çok az veriyle başaran sistemlerin ortak noktası: hiyerarşi

- **MIDI-DDSP (ICLR 2022):**
  - Yaklaşık 3 saatlik URMP verisiyle sıfırdan eğitilmiş.
  - Üç seviye: nota → icra (ifade) → sentez.
  - Melodiyi model "keşfetmek" zorunda değil; nota seviyesi olarak açıkça veriliyor.
- **POP909:**
  - 909 şarkı. Sembolik modeller bu kadar küçük veriyle bile tam şarkı üretebiliyor.
  - Rastgele kırpma, perde ve zaman kaydırma augmentation'ı standart.
- **İki aşamalı yöntem:** Sembolik besteci + sesleştirici. Literatürde örnekleri:
  - performans MIDI'si + MIDI sentezleyici (arXiv 2501.10222),
  - MIDI + birleştirmeli sentez + difüzyonla iyileştirme (CoSaRef, arXiv 2410.16785).
- **Ses modeline nota koşulu vermek:** MusicGen-melody, JASCO, Music ControlNet ve melodi ControlNet'li DiT (arXiv 2410.05151) melodiyi dışarıdan koşul olarak veriyor.

**Ortak ders:** Az veride melodi uçtan uca sesten öğrenilmiyor; yapıya eklenen sembolik bir ara katmanla (notalar) sağlanıyor.

## 5. Bizim deneylerimiz nerede eksik kaldı?

| Literatürdeki yol | Biz ne yaptık | Eksik |
|---|---|---|
| Çok sayıda farklı parça | 3.001 parça (diskte ~6.400 ham dosya var) | Parça çeşitliliği hiç büyütülmedi. Aday B (MTG-Jamendo) uygulanmadı |
| Zengin metin koşulu | 10 stil etiketi | Açıklama / etiket koşulu denenmedi |
| Uzun eğitim, büyük etkin batch | v2: batch 16, ~150k adım | Görülen veri literatürün ~1/5'i; val kaybı düzleşti, bu da veriyle sınırlı olduğumuzu düşündürüyor |
| Sembolik besteci + nota koşullu sesleştirici | Nota rehberi pilotu (75 sn veri, 300 adım) ve kroma adaptörü (240k parametre, 2.000 adım, donmuş taban): ikisi de geçmedi | **Tam ölçekli iki aşamalı sistem hiç kurulmadı.** Pilotlar çok küçüktü; olumsuz sonuçları bu yolu çürütmez |
| Augmentation (perde/zaman kaydırma, beat-senkron mixup) | Ton kaydırma yalnızca token transformer'ında | Hibritte augmentation yok; mixup hiç denenmedi |
| SSM gibi eğitimde verimli mimari | Transformer, DiT | Denenmedi |
| Çok dinleyici | Tek dinleyici | Küçük farklar istatistiksel olarak gösterilemiyor (v2: Holm p = 0,057) |

## 6. "Hazır bir katman ekleyip yeniden eğitmek gerekiyor mu?"

**Hayır, bu zorunlu değil.** Literatürdeki standart iş akışı şöyle:

1. **Hazır ve donmuş araçlar:** ses kodlayıcı (DAC/EnCodec/VAE), metin kodlayıcı (T5/CLAP), etiketleyici (Basic Pitch gibi). Bunlar üreticiye "ön eğitilmiş katman" olarak eklenmez, dışarıda kalır.
2. **Sıfırdan eğitilen üretici.** Makalede "üretici sıfırdan eğitildi" denir. Hibrit kurulumumuz tam olarak bu.
3. **Az veride melodi için ek sembolik seviye:**
   a. Sembolik besteci (nota rulosu üretir),
   b. nota koşullu sesleştirici (ruloyu sese çevirir).

Hazır bir üreticinin ağırlıklarını alıp uyarlamak ince ayardır; o zaman model artık "sıfırdan" sayılmaz. Bu ayrı bir yol: ACE + LoRA pilotu.

## 7. Projeye öneri — literatürden yapılan çıkarım (ölçülmedi)

Sıfırdan yolda en güçlü aday, eldeki altyapıyla kurulabilecek **iki aşamalı sistem**. Hazır olan altyapı:
- Bütün train verisi için Basic Pitch nota ruloları (25 fps, ACE gizilleriyle hizalı) zaten var.
- v2, REPA ile bu ruloyu zaten içsel olarak öğreniyor.

**Önerilen sistem:**
1. **Besteci:** Stilden nota rulosu üreten küçük bir sembolik model.
   - Sembolik veri sesten çok daha yoğun bilgi taşıdığı için 202 saat burada çok daha değerli.
   - İstenirse açık MIDI verisi (Lakh, POP909) eklenebilir.
   - Perde ve zaman kaydırma augmentation'ı ucuz.
2. **Sesleştirici:** Nota rulosunu koşul olarak alan DiT (v2 mimarisi, MIDI-REPA yerine nota koşulu). Bu MIDI → ses demek; görev "beste yapmak"tan "çalmak"a iner, az veriyle öğrenilmesi çok daha kolay.
3. **Değerlendirme:** İki ayrı soru. (a) Gerçek ruloyla sesleştirme melodiyi koruyor mu? (b) Üretilen ruloyla bütün zincir sıfırdan sistemi ve v2'yi geçiyor mu?

**Paralel ve tamamlayıcı adım:** Farklı parça sayısını büyütmek (MTG-Jamendo). Validation ve test mühürlü kalır, yeni veri yalnızca train'e girer.

## Kaynaklar

- Lee, Hsieh, Chen, Tsai, Yang (2026). Training-Efficient Text-to-Music Generation with State-Space Modeling. https://arxiv.org/abs/2601.14786
- Chen ve diğ. (2023). MusicLDM: Enhancing Novelty in Text-to-Music Generation Using Beat-Synchronous Mixup Strategies. https://arxiv.org/abs/2308.01546
- Wu ve diğ. (2022). MIDI-DDSP: Detailed Control of Musical Performance via Hierarchical Modeling. https://arxiv.org/abs/2112.09312
- Wang ve diğ. (2020). POP909. https://arxiv.org/abs/2008.07142
- Editing Music with Melody and Text: Using ControlNet for Diffusion Transformer. https://arxiv.org/abs/2410.05151
- CoSaRef: Annotation-free MIDI-to-Audio Synthesis. https://arxiv.org/abs/2410.16785
- Expressive performance MIDI + sentezleyici. https://arxiv.org/abs/2501.10222
- BandCondiNet (ESWA 2025, doi 10.1016/j.eswa.2025.130059). https://www.academia.edu/144609014
- Civit-Masot ve diğ. (ESWA 2022), sistematik derleme. https://idus.us.es/bitstream/11441/140136/1/ESA_civit-masot_2022_systematic.pdf
- Wang ve diğ. (NCA 2024), A review of intelligent music generation systems. https://acousticslab.org/RECA293/293Files/293Downloads/WangEtAl2024_A_review_of_intelligent_music_generation_systems.pdf
- Low-resource adapter çalışması (MusicGen/Mustango). https://arxiv.org/abs/2506.21298
- LoRA + AudioLDM (MDPI Applied Sciences 2025). https://www.mdpi.com/2076-3417/15/15/8646
