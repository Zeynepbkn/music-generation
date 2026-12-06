# veri_kontrolleri

Model eğitimi değil; veri hazırlanırken yapılan kontroller.

- `griffin_lim/` (`python src/data/griffin_lim_check.py`): 10 parçadan 10'ar saniyelik kesitler, hem orijinal hem de mel → Griffin-Lim (64 iterasyon) → ses dönüşümünden geçmiş hali. Bu dönüşümün tek başına ne kadar kayıp yarattığını gösterir. Rapor: `griffin_lim_report.csv`.
- `temizlik_dinleme/` (`python src/data/make_listening_set.py`): Veri temizliği için hazırlanan dinleme sayfası. Puanlar `data/manifests/listening_ratings.csv` dosyasında.
- `kalite_basamaklari/`: Aynı kesitin orijinal 44 kHz, 22 kHz ve mel + Griffin-Lim halleri (`docs/quality_issues_and_fixes.md`, B4).
