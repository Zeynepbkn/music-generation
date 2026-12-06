# Basic Pitch yalnız nota etiketi hazırlamak için: iki kesitlik kontrol

20 Kasım 2026. Kullanıcı, üreticinin kendi eğittiğimiz model olarak kalması ve hazır ağırlıkların yalnız nota
çıkarıcısı olarak kullanılması yaklaşımını açıkça seçti. Bu deneyde müzik üreticisi eğitilmedi/değiştirilmedi.

## Kurulum ve köken

Spotify Basic Pitch 0.4.0, proje altındaki `.deps/basic_pitch` içine bağımlılıksız kuruldu.
Ek yardımcı paketler: pretty_midi 0.2.11.post0, mir_eval 0.8.2, mido 1.3.3, resampy 0.4.2.
Sistemdeki ONNX Runtime 1.26.0 ve mevcut bilimsel Python paketleri kullanılıyor. Paket yalnız bu opsiyonel
nota çıkarıcısı betiğinin import yoluna eklenir; ana uygulamanın model yükleme yolu değiştirilmez.

Python 3.12 için paketin varsayılan TensorFlow bağımlılık kurulumu kullanılmadı; resmi pakette bulunan
`saved_models/icassp_2022/nmp.onnx`, resmi ONNX çıkarım yolu ve CPUExecutionProvider ile çalıştırıldı.
TensorFlow, CoreML ve TFLite kurulmadı; bunların yokluğuna dair paket uyarıları ONNX başarısızlığı değildir.
Paket içindeki lisans ve atıf dosyaları korunur. Kod ve model kaynağı:
https://github.com/spotify/basic-pitch .

```
python -m pip install --target .deps/basic_pitch --no-deps basic-pitch==0.4.0 pretty_midi==0.2.11.post0 mir_eval==0.8.2 mido==1.3.3 resampy==0.4.2
python -X utf8 src/eval/basic_pitch_comparison.py
```

Bu komutlar mevcut NumPy, SciPy, librosa, scikit-learn, six, packaging ve ONNX Runtime ortamını varsayar.
Numba önbelleği çalışma alanındaki `data/cache/numba` klasöründedir.

## Sabit karşılaştırma

Çıkarımdan önce seçilen ve kullanıcının zaten dinlediği aynı iki ~15 saniyelik kesit:

- `nota14_a99362`, soundtrack, track_1056577: pYIN 2 nota, zaman kapsamı yaklaşık %8,4.
- `nota31_449f0c`, newage, track_0061455: pYIN 19 nota, zaman kapsamı yaklaşık %20,0.

Basic Pitch varsayılanları: onset 0,5, frame 0,3, en az 127,70 ms, melodia_trick açık; eşik taraması yok.
Resmi `predict()` pencereleme/birleştirme ve saniyeye dönüşümünü kullanır. Sonifikasyon için olaylar gerçek
kesit sınırına kırpılır. Kaynak ses dosyası SHA-256 doğrulanır. Model dosyası, inference.py hash'i, paket
sürümleri ve ayarlar provenance.json'a kaydedilir. Değişik model/ayarlarla var olan karşılaştırmanın üstüne yazılmaz.

Yeni çıkarımda sırasıyla 41 ve 110 nota olayı, her iki örnekte yaklaşık %99,2 birleşik zaman kapsamı çıktı.
Bu, artık yalnız kısa bir başlangıç sesinin bulunmadığını gösterir; nota doğruluğu veya melodik başarı değildir.
Kapsam örtüşen notaların birleşimidir, toplam sürelerin hatalı biçimde üst üste toplanması değildir.

## Dinleme

```
python -X utf8 src/eval/listening_server.py --page experiments/basic_pitch_iki_kesit/sayfa --out experiments/basic_pitch_iki_kesit/inceleme.csv --port 8630
```

Sayfa: http://localhost:8630/ . Her örnekte orijinal, eski pYIN notaları, yeni Basic Pitch notaları ve yeni
notalarla orijinalin karışımı bulunur. Her iki nota seslendirmesinde aynı basit harmonik tını kullanılır;
ses yüksekliği -20 LUFS hedefine eşitlenir ve gerekirse tepe sınırlaması yapılır. Bu seslendirme piyano
kaydı değildir; nota hareketi ve zamanlamasını incelemek içindir. Pitch bend ve ifade ayrıntıları taklit edilmez.

Basic Pitch aynı anda birden fazla nota çıkarır; ana melodi ayrıca ayrılmadı. Akor/eşlik notaları bulunabilir.
Yeni çıktıyı otomatik olarak monofonik ana melodi etiketi saymak doğru olmaz. Aktivasyon büyüklükleri de
doğruluk olasılığı değildir. MIDI, CSV, JSON ve ham aktivasyon NPZ dosyaları `sayfa/notes` altında saklanır.
İnsan kontrolü olumlu olmadan 36 kayda yaygınlaştırma veya yeni eğitim otomatik başlatılmaz.

İnceleme bitince `python -X utf8 src/eval/basic_pitch_comparison.py --analyse` cevapları sayar.
İki örnekten istatistiksel veya genel bir başarı iddiası çıkarılmaz; sonuç yeni eğitim veya 36 kaydın
otomatik etiketlenmesini tetiklemez.
