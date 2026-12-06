# Jamendo nötr parçalar, 6. tur + reggae (dinleme)

**Amaç:** Train setini büyütmek ve 5. turda bozulan stil oranını düzeltmek. 5. turda jazz alınmadığı için jazz payı mühür sınırının (%25,8 ± 2) altına düşüyordu; 5. turun 114 uygun parçası bu yüzden bekliyor (`../jamendo_notr_dinleme_5/README.md`). Kullanıcının isteğiyle (17 Kasım 2026) reggae parçaları da eklendi.

**Seçim:**
- 6. tur: `src/data/select_jamendo_neutral.py --seed 6 --quota jazz=90,ambient=55,easylistening=55 --exclude <1.–5. nötr tur ve etnik tur>`. 200 parça, 15,0 saat. Kota, beklenen uygun oranlarına göre (jazz %80, ambient ~%35, easylistening ~%40) 5. ve 6. tur birlikte eklendiğinde bütün stiller ±2 puan içinde kalacak şekilde seçildi.
- Reggae: `--seed 7 --require-genre reggae --as-other --tiers 0,1 --quota other=100` (aynı dışlamalar). `genre:reggae` taşıyan ve bizim stillerimizden hiçbirini taşımayan parçalar **other** stiline girer; "other" zaten bizim stillerimize girmeyen sakin parçaların stili ve payı alt sınıra yakındı (%3,5, mühürlü %4,4). 100 parça, 7,0 saat. Havuz: 841 parça, 138 sanatçı.
- Hepsi indirildi ve doğrulandı (200/200, 100/100). Her sanatçıdan 1 parça. Bir reggae parçasının ortası sessiz olduğu için sayfaya konmadı (299 kesit).

**Dosyalar:** `data/manifests/jamendo_neutral6_{selection,downloads}.csv`, `data/manifests/jamendo_reggae_{selection,downloads}.csv`, indirme logları aynı klasörde. Sayfanın parça listesi: `sayfa_parcalari.csv` (reggae burada `other_reggae` grubunda; manifest'e `other` olarak girer).

**Dinleme:** `sayfa/`, port 8620, 15 sn kesitler, cevaplar `puanlar.csv`. Seçenekler: Uygun / Uygun değil / Vokal var.

**Sınır:** Validation/test'teki "other" parçalarında reggae yok; reggae eklenince train'deki "other" içeriği değerlendirme setinden biraz farklılaşır. Oran ve sanatçı mührü bozulmaz.

Eklemek için (5. turla birlikte):
```
python src/data/add_listened_tracks.py --downloads data/manifests/jamendo_neutral6_downloads.csv --ratings "experiments/veri_kontrolleri/jamendo_notr_dinleme_6/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), neutral"
python src/data/add_listened_tracks.py --downloads data/manifests/jamendo_reggae_downloads.csv --ratings "experiments/veri_kontrolleri/jamendo_notr_dinleme_6/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), reggae"
python src/data/preprocess.py
python src/data/split_dataset.py
python src/data/frozen_splits.py check
python src/data/export_tokens.py --splits train
```

**Sonuç (17 Kasım 2026):** 299 kesitin 167'si uygun, 62'si uygun değil, 70'inde vokal var.

| Grup | Uygun / Uygun değil / Vokal |
|---|---|
| jazz | 63 / 17 / 10 |
| easylistening | 40 / 14 / 1 |
| ambient | 30 / 24 / 1 |
| other_reggae | 34 / 7 / 58 |

- Reggae'nin %59'unda vokal var (Jamendo bunu etiketlemiyor).
- Eklenen: 6. tur 133 parça (9,4 saat), reggae 34 parça (2,5 saat, `other`). 5. turun bekleyen 114 parçası ve ukulele turunun 34 parçası da aynı anda eklendi.
- `split_dataset.py` yeni manifesti yazdı, `frozen_splits.py check` geçti, validation/test değişmedi. Mel ve token önbellekleri tamam (eksik 0).
- **Train artık 2.950 parça, 199,1 saat (ham süre), 805 sanatçı.** Stil payları mühürlü oranların ±2 puanı içinde: jazz %24,2 (%25,8), other %5,2 (%4,4), lofi %4,7 (%5,7).
- Özet: `data/manifests/veri_ozeti.json` (`src/data/data_summary.py`). Zincir çıktısı: `../ekleme_2026-11-17_log.txt`. Ekleme öncesi yedek: `data/manifests/yedek_2026-11-17/`.
