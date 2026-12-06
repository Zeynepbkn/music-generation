# Jamendo nötr parçalar elemesi (dinleme)

**Amaç:** MTG-Jamendo'nun "nötr" parçalarından eğitime uygun olanları kulakla seçmek. Nötr parça: sakin etiketi yok, ama dışlanan ruh hali, tür ya da vokal etiketi de yok. Sakin etiketli Jamendo parçaları tükendi. FMA'da uygun oranı %37'de kaldı; ilk Jamendo temizlik dinlemesinde bu oran %71'di.

**Seçim** (`src/data/select_jamendo_neutral.py`, seed 1):
- İlk Jamendo seçimiyle aynı kurallar: tek stil, en az 60 sn, dışlanan etiket yok, sanatçı başına sınır.
- Yalnızca manifest'te olmayan parçalar alındı. Mühürlü validation/test sanatçıları çıkarıldı.
- 8 stile eşit dağıtılmış 100 parça, her sanatçıdan 1. Toplam 7,1 saat, 1,2 GB.
- Stillere göre aday havuzu: electronic 4.679, ambient 2.205, easylistening 1.677, classical 1.651, soundtrack 1.588, jazz 706, chillout 657, newage 101.
- Lofi ve "other" Jamendo'da yok.

**Dosyalar:**
- `data/manifests/jamendo_neutral_selection.csv`
- `data/manifests/jamendo_neutral_downloads.csv`: indirilenler, seçimdeki Jamendo etiketleri eklenmiş hâliyle.
- Ses dosyaları: `data/raw/jamendo/<stil>/`

**Dinleme:**
- `sayfa/`, port 8605. Cevaplar `puanlar.csv` dosyasına otomatik kaydediliyor.
- Seçenekler: Uygun / Uygun değil / Vokal var.
- Yalnızca "Uygun" işaretlenen parçalar eğitime eklenir:
```
python src/data/add_listened_tracks.py --downloads data/manifests/jamendo_neutral_downloads.csv --ratings "experiments/veri_kontrolleri/jamendo_notr_dinleme/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), neutral"
python src/data/preprocess.py
python src/data/split_dataset.py
python src/data/export_tokens.py --splits train
```

**Sonuç (7 Kasım 2026):** 100 parçanın 49'u uygun (%49), 38'i uygun değil, 13'ünde vokal var. Vokal etiketi olmadığı halde 13 parçada vokal duyuldu; Jamendo'nun etiketleri vokali her zaman yakalamıyor.

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| classical | 8 / 4 / 1 |
| newage | 7 / 3 / 2 |
| ambient | 6 / 5 / 2 |
| chillout | 6 / 5 / 2 |
| jazz | 6 / 4 / 2 |
| soundtrack | 6 / 6 / 0 |
| easylistening | 5 / 4 / 4 |
| electronic | 5 / 7 / 0 |

Uygun bulunan 49 parça (3,3 saat) train'e eklendi; mühür kontrolü geçti. Train artık 2.426 parça. Karşılaştırma için uygun oranları: FMA %37, ilk Jamendo temizlik dinlemesi (sakin etiketli parçalar) %71.
