# Klasik kayıtlardan nota çıkarımı: ilk veri denetimi

19 Kasım 2026. Mevcut klasik train kayıtlarından beş kısa kesit. Yeni eğitim veya hazır transkripsiyon ağırlığı yok.

## Seçim ve yöntem

`tracks.csv` içindeki classical/train kayıtlarından yalnız bir enstrüman etiketi taşıyanlar seçilir;
orkestra/senfonik etiketler dışlanır. Sıra flüt, obua, keman, viyolonsel, klarnet, klasik gitar, piyano;
eşitlikler track_id sırasıyla. İlk beş adayın orta ~12 saniyesi, mevcut temizlenmiş zaman çizelgesinde ve
token sınırına hizalanmış biçimde alınır. Metadata etiketi solo veya tek sesli olduğunun kanıtı değildir.
Yalnız train kullanılır; eski modeller, rehber önbelleği ve validation/test ayrımları değiştirilmez.

pYIN: 11.025 Hz, frame 1024, hop 128, C2–C7, 0,2 yarım ses çözünürlük. Hazır sinir ağı kullanılmaz.
Seslilik olasılığı en az 0,7 olan karelerde perde yarım sese yuvarlanır; sesli blok içinde üç-kare medyan
uygulanır. En az 70 ms süren nota olayları tutulur. Bunlar pilot için seçilmiş sabit eşiklerdir; doğruluk
garantisi veya ana melodi seçme mekanizması değildir. Hızlı geçişler filtrelenebilir; bas/eşlik ve oktav hataları mümkündür.

Emin olunmayan aralıklar nota ile doldurulmaz, doğrulanmış sus sayılmaz. JSON'da `unlabelled_intervals`
olarak tutulur. Gelecek bir eğitimde bu aralıklar otomatik olarak “sus” hedefi yapılmamalıdır.

## Çıktılar

- `sayfa/audio/`: orijinal, çıkarılan olayların basit harmonik tınıyla seslendirmesi ve ikisinin karışımı.
  Seslendirme öğrenilmiş müzik üretimi veya piyano kaydı değildir; nota yönünü ve zamanını dinlemek içindir.
- `sayfa/notes/`: başlangıç/bitiş, MIDI nota numarası, oktavlı nota adı, seslilik olasılığı içeren CSV/JSON;
  ham pYIN tahminleri NPZ. Zamanlar hem kesite hem temizlenmiş kaynak parçaya göre kayıtlıdır.
- `sayfa/plots/`: tahmini perde/nota olayları ve seslilik olasılığı grafikleri. Bunlar gerçek nota etiketleriyle
  karşılaştırma grafiği değildir; doğru etiket henüz yoktur.
- `setup.json`: kaynaklar, kesit konumları, ses hash'leri, metadata ve sayısal özetler.
- `inceleme.csv`: kullanıcının “uygun / düzeltilmeli / uygun değil” cevapları.

```
python -X utf8 src/eval/check_note_extraction.py
python -X utf8 src/eval/classical_note_audit.py
python -X utf8 src/eval/listening_server.py --page experiments/klasik_nota_rehberi_kontrolu/sayfa --out experiments/klasik_nota_rehberi_kontrolu/inceleme.csv --port 8626
```

Kontrol sayfası: http://localhost:8626/ . İnsan incelemesi bitince:

```
python -X utf8 src/eval/classical_note_audit.py --analyse
```

Hiçbir sonuç otomatik eğitim başlatmaz. Bütün örnekler başlangıçta `human_verified=false` işaretlidir.
İnsan onayı olmayan tahminler güvenilir nota etiketi diye kullanılmaz. Tek dinleyicinin kesit onayı da her
notanın hatasız olduğu anlamına gelmez; eğitimden önce gerekirse olay bazında düzeltme yapılır.

Kontrol testi bilinen La4/Do5 notalarında pYIN kimlik ve zamanlamasını, düşük olasılıklı karelerin reddini,
sus bölgelerinde nota üretmemeyi ve seslendirmenin sonlu/taşmasız olmasını sınar. Bu test, çok sesli gerçek
kayıtlarda ana melodinin doğru çıkarıldığını kanıtlamaz.
