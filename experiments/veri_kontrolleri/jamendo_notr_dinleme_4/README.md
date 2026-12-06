# Jamendo nötr parçalar elemesi, 4. tur (dinleme)

**Seçim:** `src/data/select_jamendo_neutral.py --seed 4 --quota newage=12,soundtrack=10,classical=10,electronic=8,chillout=5,easylistening=5 --exclude <1.–3. tur seçimleri>`
- 50 parça, 2,9 saat. Hepsi indirildi ve doğrulandı. Her sanatçıdan 1 parça.
- **Bu turda az verili stiller öne alındı.** Train'de newage 118, soundtrack 166 ve electronic 134 parça.
- Jazz (649 parça) ve ambient (376 parça) zaten büyük olduğu için bu turda alınmadı.
- Newage'de 59 aday kalmıştı; 12'si alındı.

**Dosyalar:** `data/manifests/jamendo_neutral4_selection.csv`, `data/manifests/jamendo_neutral4_downloads.csv`

**Dinleme:**
- `sayfa/`, port 8612. Cevaplar `puanlar.csv` dosyasına otomatik kaydediliyor.
- Eklemek için 2. turdaki komutlar, `neutral4` dosyalarıyla.

**Sonuç (8 Kasım 2026):** 50 parçanın 30'u uygun (%60), 19'u uygun değil, 1'inde vokal var.

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| newage | 11 / 1 / 0 |
| classical | 8 / 2 / 0 |
| soundtrack | 4 / 6 / 0 |
| chillout | 3 / 2 / 0 |
| easylistening | 3 / 2 / 0 |
| electronic | 1 / 6 / 1 |

- 30 parça (1,7 saat) train'e eklendi; mühür kontrolü geçti.
- Train artık 2.598 parça. Sessiz bölümler kırpıldıktan sonra 174,1 saat; ham süre 176,2 saat.
