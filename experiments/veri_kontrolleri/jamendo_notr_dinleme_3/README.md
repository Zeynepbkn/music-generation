# Jamendo nötr parçalar elemesi, 3. tur (dinleme)

**Seçim:** `src/data/select_jamendo_neutral.py --seed 3 --quota classical=22,chillout=20,soundtrack=18,easylistening=16,newage=15,jazz=14,electronic=13,ambient=12 --exclude <1. ve 2. tur seçimleri>`
- 130 parça, 8,0 saat, 1,3 GB. Hepsi indirildi ve doğrulandı.
- 1. ve 2. turda dinlenen parçalar dışarıda bırakıldı. Manifest'teki parçalar ve mühürlü sanatçılar da dışarıda.
- Her sanatçıdan 1 parça.
- **Stil dağılımı 2. turun uygun oranlarına göre ayarlandı:**
  - Daha fazla: classical (2. turda %88 uygun), chillout ve soundtrack.
  - Daha az: ambient (%25) ve electronic (%33).
  - Jazz verimli (%80), ama zaten en büyük stil (train'de 638 parça) olduğu için 14'te tutuldu.
- Newage'de yalnızca 74 aday kalmıştı; 15'i alındı.

**Dosyalar:** `data/manifests/jamendo_neutral3_selection.csv`, `data/manifests/jamendo_neutral3_downloads.csv`

**Dinleme:**
- `sayfa/`, port 8610. Cevaplar `puanlar.csv` dosyasına otomatik kaydediliyor.
- Eklemek için 2. turdaki komutlar, `neutral3` dosyalarıyla.

**Sonuç (8 Kasım 2026):** 130 parçanın 74'ü uygun (%57), 43'ü uygun değil, 13'ünde vokal var.

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| classical | 15 / 5 / 2 |
| newage | 13 / 1 / 1 |
| jazz | 11 / 2 / 1 |
| soundtrack | 10 / 4 / 4 |
| chillout | 9 / 9 / 2 |
| ambient | 6 / 5 / 1 |
| easylistening | 6 / 9 / 1 |
| electronic | 4 / 8 / 1 |

- 74 parça (4,4 saat) train'e eklendi; mühür kontrolü geçti.
- Train artık 2.568 parça, 172,4 saat. Mel ve token önbellekleri güncellendi.
