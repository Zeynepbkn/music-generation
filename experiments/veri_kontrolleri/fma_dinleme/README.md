# FMA veri elemesi (dinleme)

**Amaç:** FMA'dan indirilen 1.531 parçanın (120,5 saat) eğitim verisine uygun olup olmadığını stil stil kontrol etmek. FMA'da ruh hali ve vokal etiketi yok; bu yüzden sakinlik ve vokal kulakla kontrol ediliyor.

**Yöntem:** Jamendo temizlik dinlemesiyle aynı.
- Her stilden 10 parça, sanatçılara dağıtılarak seçildi (seed 0). Her parçanın ortasından 30 saniye alındı.
- Classical'da 9 parça var: `070418.mp3` kesilemedi.
- Her parça için üç seçenek: Uygun / Uygun değil / Vokal var.
- Otomatik ön süzgeç (vokal ve enerji tespiti) kullanılmadı. Önce bu örneklemle ne kadarının uyduğu ölçülüyor.

**Karar kuralı** (`src/data/review_listening.py`, Jamendo ile aynı):
- Bir stilde "Uygun" oranı **≥ %70** ise stil tutulur. Dinlenmeyen parçalar da girer, kota sırasına göre.
- **%50–70** ise kurallar sıkılaştırılır: ya bütün parçalar dinlenir ya da ek bir süzgeç kullanılır.
- **< %50** ise stil FMA'dan alınmaz.
- "Uygun değil" ya da "Vokal var" işaretli parçalar her durumda çıkarılır.

**Çalıştırma:**
```
python src/data/make_listening_set.py --manifest data/manifests/fma_downloads.csv --out-dir experiments/veri_kontrolleri/fma_dinleme/sayfa --tracks-per-group 10 --key fma-ratings --title "FMA Veri Elemesi"
python src/eval/listening_server.py --page experiments/veri_kontrolleri/fma_dinleme/sayfa --out experiments/veri_kontrolleri/fma_dinleme/puanlar.csv --port 8603
python src/data/review_listening.py --ratings experiments/veri_kontrolleri/fma_dinleme/puanlar.csv --manifest data/manifests/fma_downloads.csv
```

**1. tur sonucu (89 parça, `puanlar.csv`):** Toplam 35 parça uygun (%39). Jamendo temizlik dinlemesinde bu oran %71'di.

| Stil | Uygun / Uygun değil / Vokal | Karar |
|---|---|---|
| chillout | 8 / 0 / 2 | tut |
| classical | 5 / 3 / 1 | sıkılaştır |
| lofi | 5 / 5 / 0 | sıkılaştır |
| newage | 6 / 3 / 1 | sıkılaştır |
| ambient | 3 / 7 / 0 | çıkar |
| easylistening | 3 / 6 / 1 | çıkar |
| electronic | 1 / 9 / 0 | çıkar |
| jazz | 4 / 6 / 0 | çıkar |
| soundtrack | 0 / 9 / 1 | çıkar |

- **Ambient:** FMA'nın "Ambient" kategorisi büyük ölçüde deneysel drone ve ses sanatı. İndirilen 110 parçanın 71'inde Experimental türü var.
- **Newage:** 10 parçası, bir rap mixtape'inden (OpVious, 2016) geliyordu. Bundan sonra Rap ve vokal hip-hop türleri seçim dışında (`configs/data.yaml`).

**Benzerlik puanlaması (`src/data/score_fma.py`, `benzerlik_degerlendirme.json`):** Parçalar CLAP (laion/larger_clap_music) ile vektöre çevrildi. Puanları ne kadar tahmin ettiği, birini dışarıda bırakarak hesaplanan AUC ile ölçüldü:

| Yöntem | AUC |
|---|---|
| Dinleyicinin "uygun" dediklerine benzerlik | yaklaşık 0,5 (işe yaramıyor) |
| Metin tarifiyle eşleşme | 0,53 |
| Vokal tespiti | 0,38 |
| Aynı stildeki mevcut train parçalarına benzerlik (en yakın 10) | 0,74 |

En benzer 10 parçanın %60'ı uygun; bu doğrudan ekleme için yetmiyor. Benzerlik puanı yalnızca hangi parçaların önce dinleneceğini belirlemek için kullanılıyor.

**Eğitime eklenenler (7 Kasım 2026):** 1. turda "Uygun" işaretlenen 35 parça (2,6 saat) eklendi.
- Adımlar: `src/data/add_listened_tracks.py --downloads data/manifests/fma_downloads.csv --ratings "experiments/veri_kontrolleri/fma_dinleme/puanlar*.csv" --source fma_full` → `preprocess.py` → `split_dataset.py` → `export_tokens.py --splits train`.
- Hepsi train'e girdi; mühür kontrolü geçti. Train artık 2.345 parça.
- Ekleme öncesi manifest yedeği: `data/manifests/yedek_2026-11-07/`.

**2. tur (`sayfa_2/`, `puanlar_2.csv`, port 8604):**
- 1. turda dinlenmemiş parçalar.
- Rap ve vokal hip-hop türleri hariç.
- Her stilde mevcut train parçalarına en benzer 10 parça, sanatçı başına en fazla 2.
- Uygun işaretlenen parçalar eğitim verisine eklenecek.

**2. tur sonucu (90 parça):** 32 parça uygun (%36). Benzerliğe göre öne alınan parçalar, 1. turdaki rastgele seçime (%39) göre daha sık uygun çıkmadı.

| Stil | Uygun / Uygun değil / Vokal |
|---|---|
| classical | 7 / 2 / 1 |
| jazz | 6 / 4 / 0 |
| chillout | 5 / 5 / 0 |
| easylistening | 5 / 4 / 1 |
| ambient | 4 / 6 / 0 |
| electronic | 2 / 7 / 1 |
| lofi | 1 / 8 / 1 |
| newage | 1 / 9 / 0 |
| soundtrack | 1 / 8 / 1 |

Bu 32 parça da eklendi. İki turda toplam **67 parça, 5,2 saat** eklendi; train 2.377 parça. Mühür kontrolü geçti.

| Stil | Eklenen |
|---|---|
| chillout | 13 |
| classical | 12 |
| jazz | 10 |
| easylistening | 8 |
| ambient | 7 |
| newage | 7 |
| lofi | 6 |
| electronic | 3 |
| soundtrack | 1 |
