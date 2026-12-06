# vocos_main: Griffin-Lim yerine sıfırdan eğitilmiş Vocos vocoder (Ç1)

**Neden:** Ses kalitesi dinlemesinde (`experiments/veri_kontrolleri/ses_kalitesi_dinleme/`, 7 Kasım 2026) Griffin-Lim, 27 gerçek parçanın 16'sında (%59) 22 kHz hâline göre daha boğuk ya da bulanık bulundu. Zincirdeki en büyük ses kaybı bu adımdaydı.

**Ne:**
- Vocos (Siuzdak, 2023): ConvNeXt gövde (8 katman, 512 boyut) mel'den STFT genliği ve fazını tahmin ediyor; ses ters STFT ile kuruluyor. Toplam 13,6 milyon parametre.
- Ayırıcılar: çok periyotlu (2, 3, 5, 7, 11) ve çok çözünürlüklü spektrogram ayırıcısı.
- Kayıplar: hinge GAN, feature matching ve log-mel L1 (ağırlık 45).
- Rastgele başlatıldı, önceden eğitilmiş ağırlık kullanılmadı.
- Kod: `src/models/vocos.py`, `src/train/train_vocos.py`, `configs/vocos.yaml`.

**Veri:**
- `src/data/export_vocoder_audio.py`, `data/cache/vocoder_audio/` klasörüne yazıyor (6,4 GB).
- Train: 2.426 parçanın her birinden 6 kesit, her kesit 10 sn.
- Validation: her parçadan sabit 3 kesit, %25, %50 ve %75 konumlarında; toplam 897 kesit.
- Test setine dokunulmadı.
- Ses, mel önbelleğiyle aynı yoldan geliyor (`preprocess.load_clean`).
- Mel girişi GPU'da hesaplanıyor; `preprocess.log_mel` ile farkı 0,00001 dB'nin altında. Normalizasyon mühürlü train istatistikleriyle yapılıyor (band_mean, band_std).
- Kırpma: 16.384 örnek (0,74 sn), batch 16. Örnekleme stil ve sanatçı dengeli.

**Eğitim:**
- AdamW, lr 5e-4, betas (0,8; 0,9); 1.000 adım ısınma, ardından kosinüs azalma.
- 200.000 adım. Saniyede yaklaşık 4,0 adımla yaklaşık 14 saat (RTX 5060 Ti, 3,8 GB).
- Validation her 10.000 adımda. En iyi checkpoint, val mel L1'e (dB) göre seçiliyor.
- Hız denemesi: `experiments/vocos_hiz_denemesi/`, 600 adım.

**Değerlendirme:** `src/eval/vocoder_comparison.py --checkpoint experiments/vocos_main/checkpoints/best.pt`
- Ölçüm: 897 validation kesitinde Vocos ile Griffin-Lim (64 iterasyon) karşılaştırılıyor: mel L1 (dB) ve çoklu çözünürlüklü log-STFT farkı. Çıktılar `diagnostics/vocoder_metrics.csv` ve `.json`.
- **Uyarı:** Bu iki ölçüm Griffin-Lim'i kayırıyor. Griffin-Lim doğrudan verilen mel genliğine uyacak biçimde optimize ediyor; fazdan gelen bulanıklığı ise bu ölçümler iyi yakalamıyor. 600 adımlık denemede Griffin-Lim mel L1 1,34 dB, Vocos 5,49 dB çıktı. Bu yüzden asıl karar dinlemeyle verilecek.
- Parlaklık ölçümleri (8 Kasım 2026'da eklendi; `audio_measures.brightness`, sessiz kareler hariç):
  - spektral merkez (Hz) ve %85 roll-off (Hz): boğuk ses ikisinde de düşük çıkar;
  - sıfır geçiş oranı (ZCR): cızırtı ve gürültüyle artar.
  - Her biri referans, Vocos ve Griffin-Lim için ayrı ayrı ölçülüyor. Raporlanan: referanstan yüzde fark, hangi sistemin referansa daha yakın olduğu ve eşleştirilmiş Wilcoxon testi.
  - İlk gözlem (600 adımlık deneme, 3 kesit): Griffin-Lim'in merkezi ve roll-off'u referansla neredeyse aynı (%2–8 farkla). Yani Griffin-Lim'de duyulan bulanıklık büyük olasılıkla tizlerin kaybı değil; fazdan gelen bir yayvanlaşma. Bu ölçümler onu tek başına yakalamayabilir.
  - Eğitilmemiş Vocos'ta ZCR referansın 2–10 katıydı, yani hışırtı vardı. Eğitim ilerledikçe bunun referans düzeyine inmesi beklenir.
- Dinleme: `diagnostics/dinleme/sayfa/`. Her stilden 4 validation parçası, toplam 40.
  - Her parçada referans (22 kHz), A ve B var. A ile B'nin hangisinin Vocos olduğu rastgele.
  - Üç sürüm aynı ses yüksekliğine (LUFS) getirildi.
  - Cevap anahtarı: `diagnostics/dinleme/cevap_anahtari.json`.
  - Sorular: Hangisi referansa daha yakın? A'da ya da B'de yeni bir bozukluk var mı?

**Sonuç (8 Kasım 2026):** 200.000 adım tamamlandı (12,9 saat). En iyi checkpoint 190.000. adımda (val mel L1 1,304 dB).

| Ölçüm (897 val kesiti) | Vocos | Griffin-Lim (64) | Vocos daha iyi | p |
|---|---|---|---|---|
| mel L1 (dB) | 1,303 | 1,345 | %42 | 0,11 |
| Log-STFT farkı | 0,685 | 0,737 | %72 | 2e-69 |
| Spektral merkez, referanstan fark | +%6,2 | +%3,8 | %25 daha yakın | |
| Roll-off, referanstan fark | +%5,8 | +%4,2 | %30 daha yakın | |
| ZCR, referanstan fark | +%13,9 | +%2,2 | %16 daha yakın | |

- **Kör dinleme (tek dinleyici, 40 kesit, her stilden 4):** Vocos 25 kesitte referansa daha yakın bulundu, 12'sinde fark duyulmadı, 3'ünde Griffin-Lim daha yakındı (binom p = 0,00003).
  - Yeni bozukluk (cızırtı, metalik ses) işaretlenen 7 kesitin 7'si de Griffin-Lim.
  - Hiçbir stilde Griffin-Lim önde değil.
- **Parlaklık ölçümleri kulağı izlemedi.** Vocos biraz daha parlak (merkez +%6) ve ZCR'ı biraz yüksek (+%14), yani hafif bir hışırtı olabilir. Buna rağmen dinlemede açık ara kazandı. Griffin-Lim'in bozukluğu spektral eğimde değil; faz kaynaklı bulanıklıkta ve metalik seste. Bunu en iyi log-STFT farkı yakaladı.
- **Karar:** Vocos, Griffin-Lim'in yerine varsayılan vocoder oldu (`src/generate/render.py` `VocosVocoder`; `generate_track.py --vocoder`, stüdyoda "Vocoder" seçimi). Ayrıca daha hızlı: 30 sn'lik parça 2 sn'de sese çevriliyor.
- **Renderer mel'inde kontrol** (`src/eval/vocoder_on_renderer.py`, `diagnostics/renderer_mel/`):
  - Kurulum: 299 validation kesitinde gerçek token'lardan renderer mel'i üretildi.
  - Log-STFT farkı: Vocos 0,858, Griffin-Lim 0,923. Vocos kesitlerin %98'inde daha iyi.
  - Kör dinleme (20 kesit): Vocos 18, eşit 2, Griffin-Lim 0 (p = 8·10⁻⁶). Bozukluk işaretlenen seslerin 13'ü Griffin-Lim, 1'i Vocos.
  - **Karar: İnce ayar gerekmedi.**
