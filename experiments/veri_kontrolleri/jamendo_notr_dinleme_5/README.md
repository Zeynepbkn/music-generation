# Jamendo nötr parçalar elemesi, 5. tur (dinleme)

**Amaç:** Train setini büyütmek. Kullanıcının kararı (17 Kasım 2026): dinlenmemiş Jamendo parçalarını 15 saniyelik kesitlerle dinleyip uygun olanları eklemek. Kurallar önceki turlarla aynı.

**Seçim:** `src/data/select_jamendo_neutral.py --seed 5 --quota classical=40,chillout=35,soundtrack=35,easylistening=30,newage=25,electronic=20,ambient=15 --exclude <1.–4. nötr tur ve etnik tur seçimleri>`
- 189 parça, 13,9 saat, 2,2 GB. Hepsi indirildi ve doğrulandı (189/189). Her sanatçıdan 1 parça.
- Yüksek verimli ve train'de az olan stiller öne alındı. Jazz (652 parça, en büyük stil) alınmadı.
- Newage'de kotaya uygun sanatçı kalmadı: 14 parça alındı.
- Kalan havuz (bu seçimden önce): ambient 2.147, chillout 599, classical 1.588, easylistening 1.623, electronic 4.614, jazz 662, newage 44, soundtrack 1.513.

**Dosyalar:** `data/manifests/jamendo_neutral5_selection.csv`, `data/manifests/jamendo_neutral5_downloads.csv` (seçimdeki etiketler eklenmiş), `data/manifests/jamendo_neutral5_indirme_log.txt`.

**Dinleme:**
- Kesit: her parçanın ortasından **15 sn** (önceki turlarda 30 sn). `make_listening_set.py --clip-s 15`.
- `sayfa/`, port 8619. Cevaplar `puanlar.csv` dosyasına otomatik kaydediliyor.
- Seçenekler: Uygun / Uygun değil / Vokal var.

Yalnızca "Uygun" işaretlenenleri eklemek için:
```
python src/data/add_listened_tracks.py --downloads data/manifests/jamendo_neutral5_downloads.csv --ratings "experiments/veri_kontrolleri/jamendo_notr_dinleme_5/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), neutral"
python src/data/preprocess.py
python src/data/split_dataset.py
python src/data/frozen_splits.py check
python src/data/export_tokens.py --splits train
```

**Sonuç (17 Kasım 2026):** 189 parçanın 114'ü uygun (%60, 7,2 saat), 64'ü uygun değil, 11'inde vokal var.

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| classical | 30 / 9 / 1 |
| soundtrack | 23 / 11 / 1 |
| chillout | 19 / 14 / 2 |
| newage | 14 / 0 / 0 |
| easylistening | 13 / 14 / 3 |
| electronic | 9 / 9 / 2 |
| ambient | 6 / 7 / 2 |

**Durum: 114 parça manifest'e eklendi ve önişlendi, ama henüz train'de değil.** `split_dataset.py` yeni manifesti yazmadı: jazz train'in %23,7'si olurdu, mühürlü setlerde %25,8 (izin ±2 puan). Bu turda jazz alınmadığı için oran bozuldu. Çözüm: 6. tur jazz ağırlıklı seçildi (`../jamendo_notr_dinleme_6/`); iki turun uygunları birlikte eklenecek. Ekleme öncesi yedek: `data/manifests/yedek_2026-11-17/`. Zincirin çıktısı: `ekleme_zinciri_log.txt`.

**Güncelleme (17 Kasım 2026):** 114 parça 6. tur, reggae ve ukulele onaylarıyla birlikte train'e girdi; mühür kontrolü geçti. Ayrıntı: `../jamendo_notr_dinleme_6/README.md`.
