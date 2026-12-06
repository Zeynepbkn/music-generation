# Ses kalitesi kontrolü: kaynak mı boğuk, veri hattı mı?

**Soru:** Eğitim verisindeki ve üretimlerdeki boğukluk kaynak dosyalardan mı geliyor, yoksa bizim 22,05 kHz'lik veri hattımızdan mı?

**Ölçüm (7 Kasım 2026):** Train'den her kaynaktan 60 parça alındı; ortadaki 30 saniyenin spektrumu ölçüldü. Bant genişliği: 1–4 kHz düzeyinin 50 dB altına kadar inen en yüksek frekans.

| Kaynak | Örnekleme hızı | Bant genişliği, medyan | En düşük %10 | 15 kHz altı |
|---|---|---|---|---|
| MTG-Jamendo (FLAC) | 44,1 / 48 kHz | 18,7 kHz | 15,4 kHz | %10 |
| Kullanıcının topladığı lofi (MP3) | 44,1 / 48 kHz | 17,2 kHz | 13,6 kHz | %13 |
| FMA (MP3) | 44,1 / 48 kHz | 20,1 kHz | 16,5 kHz | %2 |

Kaynaklar 15–20 kHz'e kadar ses içeriyor. Veri hattı ise sesi 22,05 kHz'e çeviriyor ve mel'in üst sınırı 11,025 kHz; yani modeller 11 kHz üstünü hiç görmüyor (`configs/data.yaml`, `audio.sample_rate`, `fmax`). Ölçüme göre boğukluğun asıl adayı veri hattı.

**Dinleme** (`src/eval/make_quality_listening.py`; `sayfa/`, port 8606; cevaplar `puanlar.csv`):
- Eski Jamendo train parçalarından her stilde 3 parça (seed 0), toplam 27.
- Her parçadan aynı 30 saniye iki hâliyle: **orijinal** dosya ve **modelin gördüğü** hâli (`preprocess.load_clean`: mono, 22,05 kHz, kırpılmış, ses seviyesi eşitlenmiş).
- İki soru: Orijinal iyi mi, boğuk mu? Modelin gördüğü hâl orijinale göre belirgin biçimde boğuk mu?

**Sonuç (7 Kasım 2026, tek dinleyici, 27 parça):**
- **Kaynak dosyalar iyi:** 27 orijinalin 27'si "iyi" bulundu. Eski Jamendo verisinde kalite yüzünden ayıklanması gereken parça görünmüyor.
- **22 kHz'e çevirmek parçaların yaklaşık üçte birini boğuklaştırıyor:** 27 parçanın 10'unda (%37) modelin gördüğü hâl belirgin biçimde boğuk bulundu; 17'sinde fark ya yok ya çok az.
  - Hangi parçanın etkileneceğini kaynağın bant genişliği belirlemiyor. Medyan, boğuk bulunanlarda 18,7 kHz, aynı bulunanlarda 18,6 kHz (Mann–Whitney p = 0,22).
  - Büyük olasılıkla parçanın içeriğine bağlı: 11 kHz üstünde enerjisi olan ziller, parlak sentezler, nefes ve hava sesleri.
- **2. aşama:** Aynı 27 parçaya üçüncü bir sürüm eklendi: modelin gördüğü hâlin log-mel'i, Griffin-Lim ile (64 iterasyon) sese geri çevrildi. Bugün bütün çıktılar bu yoldan geçiyor. Soru: Griffin-Lim hâli, 22 kHz hâline göre daha mı boğuk ya da bulanık? İlk iki sorunun cevapları `puanlar_2versiyon_yedek.csv` dosyasında yedekli.
- **2. aşama sonucu (7 Kasım 2026):** Griffin-Lim, 27 parçanın **16'sında (%59)** 22 kHz hâline göre daha boğuk ya da bulanık bulundu. 22 kHz'e çevirmek ise 10'unda (%37) boğukluk yaratmıştı. Yani **en büyük kayıp Griffin-Lim adımında**.

  | | Griffin-Lim aynı | Griffin-Lim daha boğuk |
  |---|---|---|
  | 22 kHz aynı (17) | 7 | 10 |
  | 22 kHz boğuk (10) | 4 | 6 |

  - Yalnızca 7 parça (%26) iki adımdan da kayıpsız geçti; 20'si (%74) en az bir adımda bozuldu.
  - Griffin-Lim'in bozduğu parçalar 22 kHz adımının bozduklarından bağımsız (Fisher p ≈ 1). Yani iki ayrı sorun var.
  - Bu, Griffin-Lim için en iyi durum: gerçek mel'den kuruldu. Modelin ürettiği mel'den kurulan ses bundan daha kötü olabilir.
  - **Karar:** Öncelik Ç1 (Vocos vocoder). Vocoder 22 kHz / 11 kHz bant sınırını çözmez. Bu yüzden 44,1 kHz konusu, vocoder'dan sonra ayrı bir adım olarak ele alınacak.
- **Üretimlerde duyulan boğukluğun tamamı bu değil.** Zincirde 22 kHz'den sonra mel + Griffin-Lim (B4) ve Transformer da var. Önceki dinlemelere göre ses zincirinin maliyeti yaklaşık 1 puan, Transformer'ınki yaklaşık 2,5 puan.
