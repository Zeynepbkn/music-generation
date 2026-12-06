# Jamendo ukulele parçaları (dinleme)

**Amaç:** Kullanıcının isteğiyle (17 Kasım 2026) ukulele ile çalınmış parçaları train'e eklemek için elemek.

**Seçim:** `src/data/select_jamendo_neutral.py --seed 8 --require-instrument ukulele --as-other --tiers 0,1 --per-artist 3 --quota other=999,easylistening=999,soundtrack=999,jazz=999,chillout=999 --exclude <1.–6. tur, reggae ve etnik tur seçimleri>`
- Jamendo'da `instrument:ukulele` etiketli 386 parça var; dışlanan etiketi olmayan ve en az 60 sn olan 259; manifest'te olmayan 221.
- Bizim stillerimizden tam biri olan parça o stile, hiçbiri olmayan **other** stiline girer. Birden fazla stilimizi taşıyan 24 parça alınmadı.
- Ukulele parçaları az sanatçıda toplanıyor (other: 141 parça, 30 sanatçı), bu yüzden sanatçı başına 3 parça alındı. Sanatçı başına toplam sınır (12) geçerli.
- 75 parça, 3,5 saat: other 56, easylistening 14, soundtrack 5. Hepsi indirildi ve doğrulandı (75/75).

**Dosyalar:** `data/manifests/jamendo_ukulele_{selection,downloads}.csv`, `data/manifests/jamendo_ukulele_indirme_log.txt`.

**Dinleme:** `sayfa/`, port 8621, 15 sn kesitler, cevaplar `puanlar.csv`. Seçenekler: Uygun / Uygun değil / Vokal var.

Eklemek için (5. ve 6. turla birlikte, `preprocess` / `split` / mühür kontrolü / token adımlarından önce):
```
python src/data/add_listened_tracks.py --downloads data/manifests/jamendo_ukulele_downloads.csv --ratings "experiments/veri_kontrolleri/jamendo_ukulele_dinleme/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), ukulele"
```

**Sonuç (17 Kasım 2026):** 75 parçanın 34'ü uygun (1,4 saat), 15'i uygun değil, 26'sında vokal var.

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| other | 21 / 9 / 26 |
| easylistening | 11 / 3 / 0 |
| soundtrack | 2 / 3 / 0 |

34 parça 5. ve 6. tur onaylarıyla birlikte train'e eklendi; mühür kontrolü geçti (`../jamendo_notr_dinleme_6/README.md`).
