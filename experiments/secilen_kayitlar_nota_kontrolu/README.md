# Kullanıcının seçtiği kaynaklardan nota çıkarımı

20 Kasım 2026. İlk kaynak listesinden 15/20, ikinci listeden 21/30 kesit onaylandı. Toplam 36 ayrı train
kesiti `experiments/melodi_kaynak_secimi/approved_pool.csv` dosyasında birleşti. Kaynak onayı, nota
etiketlerinin doğruluğunun onayı değildir. Orijinal veri ve validation/test ayrımları değiştirilmedi.

`src/eval/selected_notes_audit.py`, dinlenerek seçilmiş 15-saniyelik WAV kesitlerini olduğu gibi okur;
yeniden farklı bir bölüm kesmez veya sessizlikleri yeniden birleştirmez. Kaynak seçimleri ve kullanılan
çıkarıcının SHA-256 özeti spec.json'dadır. Orijinal kayıt ile notaların zaman eşleşmesi bu kesit üzerinde korunur.

Nota yöntemi önceki teknik çalışmayla aynı: pYIN, C2–C7, 11.025 Hz, frame 1024, hop 128, resolution 0,2;
voicing_probability >= 0,7; kısa üç-kare medyan; en az 70 ms olay. Voicing probability, doğru ana melodi
veya doğru nota olasılığı değildir. Belirsiz aralıklar `unknown`; otomatik sus etiketi veya uydurma nota yoktur.
Hazır transkripsiyon ağırlığı, ses ayırıcı ve model eğitimi kullanılmadı.

36 örneğin 20'sinde en az bir nota olayı çıktı; 16'sında hiç çıkmadı. Kalanlarda da çıkarım kısmi;
olay bulunması transkripsiyonun başarılı olduğunu göstermez. Sayfa, tüm örnekleri tekrar dinletmek yerine
ilk ekranda farklı türlerden kapsamı en yüksek dört adayı gösterir. Bu seçim yalnız inceleme kolaylığı içindir;
başarı ölçümü veya eğitim kabulü değildir. Bütün 36 örnek ayrı düğmeyle açılabilir.

- `sayfa/audio`: orijinal, basit tınıyla nota seslendirmesi ve ikisinin karışımı; 108 WAV.
- `sayfa/notes`: CSV/JSON nota olayları, belirsiz aralıklar ve ham pitch NPZ dosyaları.
- `sayfa/plots`: tahmini perde, çıkarılan notalar ve seslilik olasılığı grafikleri.
- `manifest.json`: 36 kaynağın kökeni, kesit zamanları, tahminler ve dört ilk-inceleme kimliği.
- `hazir.json`: teknik özet; kapsam, nota doğruluğu değildir.
- `inceleme.csv`: yeni nota-uyumu cevapları; kaynak seçimleri ayrı dosyalarda korunur.

```
python -X utf8 src/eval/selected_notes_audit.py
python -X utf8 src/eval/listening_server.py --page experiments/secilen_kayitlar_nota_kontrolu/sayfa --out experiments/secilen_kayitlar_nota_kontrolu/inceleme.csv --port 8629
python -X utf8 src/eval/selected_notes_audit.py --analyse
```

Sayfa: http://localhost:8629/ . Kısmi inceleme analiz edilebilir; cevapsızlar reddedilmiş sayılmaz. İnsan
çizginin melodiyi takip ettiğini onaylasa bile her notanın bağımsız doğruluğu ölçülmüş olmaz. Olay bazında
düzeltme gerekebilir. Hiçbir inceleme veya otomatik kapsam puanı kendiliğinden eğitim başlatmaz.

Bu ilk çıkarımın zayıf kalması, kullanıcının müzik seçimlerinin hatalı olduğunu göstermez. pYIN tek baskın
ses için tasarlanmıştır; insanın çok sesli kayıtta takip edebildiği ana melodiyi her zaman ayıramaz.

## İnsan incelemesi: mevcut çıkarım kullanılabilir değil

20 Kasım 2026. İlk dört örnek incelendi: üçü “takip etmiyor”, biri “düzeltilmeli”; onaylanan çizgi yok.
Kullanıcı kısa bir “dın” duyduğunu, devam eden nota dizisi olmadığını bildirdi.

Dosyalar ~15 saniye uzunluğunda; sorun yalnız oynatıcı süresi değildir. Örneğin `nota14_a99362` sesinde
sadece 0,006–1,051 ve 1,503–1,724 saniyelerde iki nota olayı vardır; gerisi sonifikasyonda sessizdir.
İlk dört örnekte kabul edilen nota süreleri kesitin yalnızca yaklaşık %7–20'sini kaplar. Bütün 36 kesitte
ortanca kapsam %0,77, en yüksek kapsam %19,97'dir. Bunlar doğruluk puanı değildir; eksikliğin büyüklüğünü gösterir.

**Karar:** Bu pYIN + 0,7 seslilik eşiği + 70 ms olay filtresiyle üretilen etiketler, devam eden ana melodi
rehberi olarak kullanılamaz. Yeni eğitim başlatılmaz; kaynak havuzu ve kullanıcının 36 kaynak onayı korunur.
Boşluklar rastgele notayla doldurulmaz, ilk nota yapay olarak uzatılmaz ve sus etiketi sayılmaz.
Tek-sesli varsayım, oktav/bas karışması ve katı eşik birlikte incelenmelidir. Yalnız daha fazla benzer kaynak
seçtirmek bu teknik sorunu çözmüş sayılmaz. Başka çıkarıcı veya başka eşikle ilerlemek ayrı bir yöntem
karşılaştırması olmalıdır; mevcut başarısız çıktı başarılı nota öğrenimi diye sunulmaz.
