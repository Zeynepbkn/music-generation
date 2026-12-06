# Mühürlü validation ve test setleri

5 Kasım 2026'da mühürlendi. Bu klasördeki dosyalar elle değiştirilmez.

| Set | Parça | Sanatçı | Süre |
|---|---|---|---|
| Validation | 299 | 81 | 20,5 sa |
| Test | 297 | 100 | 19,6 sa |

**Neden:** Bütün deneyler aynı validation parçalarıyla karşılaştırıldı; test seti en sondaki tek değerlendirmeye ayrıldı. Yeni veri eklenirse bu iki set değişmemeli. Değişirse önceki bütün sonuçlarla karşılaştırma bozulur.

**Kurallar:** `src/data/frozen_splits.py` bunları denetler.
1. Validation ve test parçaları hep aynı kalır: ne çıkarılır ne eklenir ne de başka bir sete taşınır.
2. Yeni parçalar yalnızca train'e girer.
3. Validation ve test sanatçılarının yeni parçaları eklenmez. `split_dataset.py` bu parçaları `artist_in_sealed_split` gerekçesiyle dışlar.
4. Train'in stil karışımı korunur. Her stilin train içindeki payı, mühürlü setlerdeki payından en fazla şu kadar sapabilir:
   - parça sayısında ±2 puan
   - saatte ±3 puan

   Yeni veri stillere orantılı eklenmeli. Mühürlendiğinde train'in sapması parçada 0,6, saatte 1,3 puandı.
5. Mel istatistikleri (`data/cache/mel_stats.npz`) değişmez. Bütün modeller bu istatistiklerle eğitildi. Yeni veri eklense bile yeniden hesaplanmaz; yeni parçalar aynı istatistiklerle normalize edilir.

**Nasıl denetleniyor:**
- `load_split()`: Eğitim ve değerlendirme kodlarının hepsi veriyi bu fonksiyonla okuyor. Manifest mühürü bozuyorsa çalışma başlamadan durur.
- `python src/data/split_dataset.py`: Mühür varsa arama yapmaz. Mühürlü parçaları yerinde tutar, yeni parçaları train'e koyar. Sonuç mühürü bozacaksa manifest'i yazmaz.
- `python src/data/frozen_splits.py check --deep`: Ayrıca ses, mel ve token dosyalarını ve mel istatistiklerini yeniden hash'leyip mühürdekiyle karşılaştırır.

**Dosyalar:**
- `validation.csv`, `test.csv`: Parça, stil, sanatçı, süre, dosya yolu ve ses, mel ve token dosyalarının SHA-256 değeri. Test token'ları mühürlenirken yoktu, çünkü test seti hiç kullanılmadı; o alan boş.
- `seal.json`: İki CSV'nin hash'i, mel istatistiklerinin hash'i, stil payları ve izin verilen sapma.

**Yeni veri ekleme sırası:**
1. `build_manifest.py`
2. `apply_listening.py`
3. `preprocess.py`
4. `split_dataset.py`
5. `frozen_splits.py check --deep`
6. Yeni parçalar için `export_tokens.py --splits train`

`build_manifest.py` bütün `split` alanlarını boşaltır; 4. adım bunları geri getirir. Mühürden önceki manifest'in yedeği `data/manifests/yedek_2026-11-05/` klasöründe.
