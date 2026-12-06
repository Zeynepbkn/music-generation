# Jamendo ethno parçalar elemesi (dinleme)

**Amaç:** Etnik enstrüman çeşitliliğini (ney, kalimba, sitar, perküsyon gibi) train setine katmak. Yeni bir stil açılmıyor: uygun bulunan her parça, etiketlerindeki bizim stilimize eklenir (ör. ethno + soundtrack → soundtrack). Bu yüzden mühür ve değerlendirme bozulmuyor.

**Seçim:** `src/data/select_jamendo_neutral.py --seed 5 --require-genre ethno --tiers 0,1 --per-artist 2 --exclude <1.–4. tur seçimleri>`
- Şartlar: `genre:ethno` etiketi ve bizim stillerimizden tam olarak biri. Etiket kuralları önceki turlarla aynı: dışlanan ruh hali, tür ve vokal etiketi yok, en az 60 sn.
- Daha önce dinlenen parçalar, manifest'teki parçalar ve mühürlü sanatçılar dışarıda bırakıldı.
- Bu turda sakin etiketli (tier 0) ve nötr (tier 1) parçaların ikisi de alındı.
- Sanatçı başına en fazla 2 parça. Önceki turlarda bu sınır 1'di, çünkü ethno havuzu küçük: yalnızca 47 sanatçı.
- 72 parça, 5,0 saat. Hepsi indirildi ve doğrulandı.

| Stil | Aday havuzu | Alınan |
|---|---|---|
| soundtrack | 25 | 20 |
| ambient | 29 | 19 |
| electronic | 20 | 17 |
| chillout | 4 | 4 |
| easylistening | 11 | 4 |
| newage | 13 | 3 (yalnızca 2 sanatçı) |
| jazz | 3 | 3 |
| classical | 2 | 2 |

**Dosyalar:** `data/manifests/jamendo_ethno_selection.csv`, `data/manifests/jamendo_ethno_downloads.csv`

**Dinleme:**
- `sayfa/`, port 8613. Cevaplar `puanlar.csv` dosyasına otomatik kaydediliyor.
- Eklemek için:
```
python src/data/add_listened_tracks.py --downloads data/manifests/jamendo_ethno_downloads.csv --ratings "experiments/veri_kontrolleri/jamendo_ethno_dinleme/puanlar*.csv" --source "mtg-jamendo (m-a-p/MTG), ethno"
```
Ardından 2. turdaki önişleme, split, mühür kontrolü ve token dışa aktarma komutları.

**Sonuç (8 Kasım 2026):** 72 parçanın 37'si uygun (%51), 25'i uygun değil, 10'unda vokal var (%14). Vokal oranı nötr turlardan yüksek; etnik müzikte ilahi ve mırıldanma sık.

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| soundtrack | 12 / 7 / 1 |
| ambient | 10 / 5 / 4 |
| electronic | 7 / 8 / 2 |
| jazz | 3 / 0 / 0 |
| newage | 3 / 0 / 0 |
| chillout | 1 / 2 / 1 |
| classical | 1 / 1 / 0 |
| easylistening | 0 / 2 / 2 |

- 37 parça (2,4 saat) train'e eklendi; mühür kontrolü geçti. Yedek: `data/manifests/yedek_2026-11-07/tracks_before_jamendo_ethno.csv`.
- Train artık 2.635 parça. Sessiz bölümler kırpıldıktan sonra 176,5 saat (önce 174,1). Mel ve token önbellekleri güncellendi.
