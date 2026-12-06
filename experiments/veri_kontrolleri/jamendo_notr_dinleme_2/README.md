# Jamendo nötr parçalar elemesi, 2. tur (dinleme)

**Amaç:** Transformer'ın yeniden eğitiminden önce train setine daha fazla veri eklemek. Kurallar 1. turla (`../jamendo_notr_dinleme/`) aynı.

**Seçim:** `src/data/select_jamendo_neutral.py --n 124 --seed 2 --exclude data/manifests/jamendo_neutral_selection.csv`
- 1. turda dinlenen 100 parça dışarıda bırakıldı; iki tur arasında ortak parça yok.
- Manifest'teki parçalar ve mühürlü validation/test sanatçıları da dışarıda.
- 8 stile eşit dağıtıldı: ambient, chillout, classical ve easylistening 16'şar; electronic, jazz, newage ve soundtrack 15'er. Her sanatçıdan 1 parça.
- Toplam 7,8 saat, 1,3 GB. Hepsi indirildi ve doğrulandı.
- Kalan aday havuzu büyük (ör. electronic 4.667, ambient 2.192). Tek kısıtlı stil newage: 89 aday kaldı.

**Dosyalar:**
- `data/manifests/jamendo_neutral2_selection.csv`
- `data/manifests/jamendo_neutral2_downloads.csv`: seçimdeki Jamendo etiketleri eklenmiş hâliyle.

**Dinleme:**
- `sayfa/`, port 8609. Cevaplar `puanlar.csv` dosyasına otomatik kaydediliyor.
- Seçenekler: Uygun / Uygun değil / Vokal var.

Yalnızca "Uygun" işaretlenenleri eklemek için:
```
python src/data/add_listened_tracks.py --downloads data/manifests/jamendo_neutral2_downloads.csv --ratings "experiments/veri_kontrolleri/jamendo_notr_dinleme_2/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), neutral"
python src/data/preprocess.py
python src/data/split_dataset.py
python src/data/frozen_splits.py check
python src/data/export_tokens.py --splits train
```

**Sonuç (8 Kasım 2026):** 124 parçanın 68'i uygun (%55), 43'ü uygun değil, 13'ünde vokal var (%10,5).

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| classical | 14 / 0 / 2 |
| jazz | 12 / 0 / 3 |
| chillout | 10 / 5 / 1 |
| soundtrack | 9 / 6 / 0 |
| easylistening | 8 / 5 / 3 |
| newage | 6 / 8 / 1 |
| electronic | 5 / 9 / 1 |
| ambient | 4 / 10 / 2 |

- Uygun bulunan 68 parça (4,0 saat) train'e eklendi; mühür kontrolü geçti.
- Train artık 2.494 parça, 168,1 saat. Validation ve test değişmedi.
- Mel ve token önbellekleri güncellendi.
- En verimli stiller: classical (%88) ve jazz (%80). En verimsizler: ambient (%25) ve electronic (%33).
