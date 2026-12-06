# Jamendo nötr parçalar elemesi, 7. tur (dinleme)

**Amaç:** Train setini 3.000 parçaya ve 200 saatin üstüne çıkarmak (kullanıcının isteği, 17 Kasım 2026). Başlangıç: 2.950 parça, 199,1 saat; gereken ~50 uygun parça.

**Seçim:** `src/data/select_jamendo_neutral.py --seed 9 --quota jazz=45,ambient=25,chillout=20,electronic=10 --exclude <1.–6. nötr tur, reggae, ukulele ve etnik tur seçimleri>`
- 100 parça, 7,3 saat. Hepsi indirildi ve doğrulandı (100/100). Her sanatçıdan 1 parça. Jamendo'da vokal etiketi olanlar zaten dışarıda.
- Kota, payı mühürlü orandan düşük stillere verildi: jazz %24,2 (mühürlü %25,8), ambient %14,3 (%14,9), chillout %11,0 (%11,2), electronic %5,1 (%5,2). Payı yüksek olan classical, soundtrack, newage, other ve easylistening alınmadı.

**Dosyalar:** `data/manifests/jamendo_neutral7_{selection,downloads}.csv`, `data/manifests/jamendo_neutral7_indirme_log.txt`.

**Dinleme:** `sayfa/`, port 8622, 15 sn kesitler, cevaplar `puanlar.csv`. Seçenekler: Uygun / Uygun değil / Vokal var.

Eklemek için:
```
python src/data/add_listened_tracks.py --downloads data/manifests/jamendo_neutral7_downloads.csv --ratings "experiments/veri_kontrolleri/jamendo_notr_dinleme_7/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), neutral"
python src/data/preprocess.py
python src/data/split_dataset.py
python src/data/frozen_splits.py check
python src/data/export_tokens.py --splits train
python src/data/data_summary.py
```

**Sonuç (17 Kasım 2026):** 100 parçanın 51'i uygun (3,5 saat), 40'ı uygun değil, 9'unda vokal var.

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| jazz | 28 / 11 / 6 |
| ambient | 11 / 13 / 1 |
| chillout | 8 / 10 / 2 |
| electronic | 4 / 6 / 0 |

- 51 parça train'e eklendi; `frozen_splits.py check` geçti, validation/test değişmedi, mel ve token önbellekleri tamam.
- **Train artık 3.001 parça, 202,6 saat (ham süre), 828 sanatçı.** Bütün stil payları mühürlü oranların ±2 puanı içinde; en yakın sınır lofi %4,6 (mühürlü %5,7, alt sınır %3,7).
- `data/manifests/veri_ozeti.json` güncellendi. Zincir çıktısı: `ekleme_zinciri_log.txt`. Ekleme öncesi yedek: `data/manifests/yedek_2026-11-17/tracks_7tur_oncesi.csv`.
