# Seçilen 36 kesitte Basic Pitch nota etiketleri

20 Kasım 2026. Kullanıcı ilk iki örneği “takip ediyor” seçti; ayrıca nota hareketi ve ritmin de büyük ölçüde
uyduğunu açıkça belirtti. Bu iki örneklik olumlu ön kontrolden sonra, kullanıcının önceden seçtiği 36 train
kesitine aynı çıkarıcı uygulandı. Müzik üreticisi eğitilmedi veya ağırlıkları değiştirilmedi.

## Veri ve köken

- Kaynak: `experiments/secilen_kayitlar_nota_kontrolu/manifest.json`; 36 kesit, her biri ~15 sn, toplam ~9 dakika.
- Yalnız mevcut train parçaları; ilk kaynak seçimleri, eski pYIN etiketleri ve validation/test korunur.
- Hazır etiketleyici: Spotify Basic Pitch 0.4.0, paket içindeki ICASSP 2022 ONNX, CPUExecutionProvider.
- Aynı eşikler: onset 0,5, frame 0,3, minimum 127,70 ms; eşik taraması yok.
- İlk iki örneğin aynı hash'li çıktılarını yeniden çıkarmak yerine önbellekten kullanır.
- Diğer kaynak seslerin SHA-256 değerleri onaylanan kesitlerle eşleşmeli. Çıkarıcı model/kod/paket ve kaynak
  manifest özeti `data/cache/basic_pitch_notes_v1/spec.json` içinde sabitlenir; değişirse eski havuzun üstüne yazılmaz.

Üretici kendi sıfırdan eğitilmiş modelimizdir. Etiket hazırlama aşaması hazır öğrenilmiş ağırlık kullanır;
bütün işlem hattının hiçbir hazır model kullanmadığı iddia edilmez. Paket kurulumu ve lisans/atıf bilgileri
`../basic_pitch_iki_kesit/README.md` dosyasındadır.

## Çıktılar

`data/cache/basic_pitch_notes_v1/` içinde her kesit için:

- JSON ve CSV: nota, başlangıç, bitiş, aktivasyon değeri; zamanlar kesite göredir, kaynak başlangıç bilgisi korunur.
- MIDI ve ham aktivasyon NPZ: ilk model çıktısının denetlenmesi için.
- `_guide.npz`: token zaman çizelgesiyle eşleşen `(323,88)` aktif nota ve nota başlangıcı dizileri.
  MIDI 21–108 için 88 sütun. Kare aralığına değen nota aktiftir; başlangıç kendi karesine işlenir.
- `predicted_note_present`: en az bir tahmini nota bulunan kareler. False, doğrulanmış “sus” hedefi değildir.

Bunlar açık rehber girdisi hazırlığıdır; akustik token hedeflerini içermez. Aynı anda birden fazla nota
olabilir. Ana melodi ayrılmadı. Aktivasyonlar doğruluk olasılığı, otomatik zaman kapsamı kalite puanı değildir.
İlk iki örnekte yalnız çizgi uyumu insan tarafından onaylandı; bütün olayların bağımsız doğruluğu ölçülmedi.
Diğer 34 örneğe bu onay aktarılmaz. 9 dakika etiket, büyük bir model için yeterli eğitim verisi olduğu anlamına gelmez.

```
python -X utf8 src/data/export_basic_pitch_labels.py
```

Etiketler bütün 36 kesitte üretildi. Ortanca birleşik zaman kapsamı yaklaşık %98,7; eski pYIN'daki kısa ve
seyrek olay sorunu teknik olarak azaldı. Bu sayının yüksek olması doğru melodi çıkarıldığı sonucunu vermez.

## Farklı türlerde insan kontrolü

İlk iki örnekteki newage ve soundtrack dışında kalan sekiz türden birer kesit hazırlanır. Her türde kapsamı
en yüksek aday yalnız inceleme kolaylığı için öne alınır; bu rastgele bağımsız kalite testi veya başarı oranı
tahmini değildir. Orijinal, aynı basit tınıyla çok sesli notalar ve ikisinin karışımı dinlenir.

```
python -X utf8 src/eval/listening_server.py --page experiments/basic_pitch_secilen36/sayfa --out experiments/basic_pitch_secilen36/inceleme.csv --port 8631
python -X utf8 src/data/export_basic_pitch_labels.py --analyse
```

Sayfa: http://localhost:8631/ . Kullanıcı nota hareketi, oktav ve ritmi değerlendirir; tını benzerliği tek
başına kabul koşulu değildir. Cevapsızlar reddedilmiş sayılmaz. Örnekler olumlu olsa bile tek dinleyici ve az
kesitle her notanın doğruluğu kanıtlanmış sayılmaz. Bu hazırlık yeni üretici eğitimini otomatik başlatmaz.

## Sekiz tür incelemesinin sonucu

20 Kasım 2026. Sekiz örneğin tamamı değerlendirildi: 5 “takip ediyor”, 3 “kısmen”, 0 “takip etmiyor”.
Çizgi/ritim uyumu onaylananlar: Chillout, Klasik, Hafif müzik, Lo-fi, Diğer. Kısmi kalanlar: Ambient,
Elektronik, Caz. Kaynak kimlikleri ve sonuç `inceleme_sonucu.json` dosyasında.

İlk iki New age/Film müziği örneğiyle toplam 10 kesit insan incelemesinden geçti; 7'sinde çizgi uyumu
onaylandı, 3'ü kısmi. Diğer 26 kesitte otomatik etiket var, insan nota-uyumu onayı yok. Kaynak müzik
seçimindeki 36 “uygun” oyu, bu nota-uyumu onayıyla karıştırılmaz.

Doğrudan onaylı 7 kesit yaklaşık 105 saniyedir. Tam bir üretici eğitimi için yeterli veri diye sunulamaz;
rehberin teknik olarak öğrenilebildiğini sınayan küçük bir denemeye başlangıç olabilir. Böyle bir deneme,
ezberleme ile görülmeyen rehbere uyumu ayrı raporlamalıdır. Mevcut mühürlü validation/test değiştirilemez.

Bir sonraki tasarım, 12 sınıflı kroma yerine gerçek oktavlı nota etkinliği ve başlangıç/süre bilgisiyle
koşullamayı sınar. Bunu küçük veri/hesaplama bütçesiyle kontrol etmeden uzun eğitime veya türden nota planı
üreten ikinci aşamaya geçilmez. Basic Pitch yalnız veri etiketleyicisidir; şu ana kadar üretici yeni
nota rehberiyle eğitilmedi ve yeni besteleme başarısı gösterilmedi.
