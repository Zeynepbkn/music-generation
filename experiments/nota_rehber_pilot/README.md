# Nota rehberi pilotu

Beş dinlenmiş kesitle 300 adım, yalnız nota kodlayıcısı ve çapraz dikkat bağlantısı eğitildi. Başlangıç ağırlıkları
100.000 adımlık ton kaydırmalı Transformer'dan alındı. Rehber her karede aktif oktavlı notaları, nota başlangıçlarını
ve tahmini nota varlığını taşır. Çapraz dikkat sekiz kare ileriye bakabilir. Eğitim ve üretim için aynı rehber
penceresi ve gecikmeli token eşlemesi kullanılır. Dosya özeti ve kesit kimlikleri `config.json` içindedir.

İlk iki onaylı kesit, film müziği ve New age, adaptörün eğitiminden ayrıldı. Her ikisi de önceki Transformer'ın
orijinal eğitim havuzundan geldiği için bu karşılaştırma adaptöre özgü bir kontrol olarak yorumlanır. Toplam
pilot eğitim sesi yaklaşık 75 saniyedir. Rehberler çok sesli Basic Pitch tahminleridir ve eşlik içerebilir.

| Kontrol kesiti | Doğru rehber | Diğer kesitin rehberi | Rehbersiz |
|---|---:|---:|---:|
| Film müziği | 4,9255 | 5,4319 | 2,4612 |
| New age | 6,1182 | 5,8679 | 4,0440 |

Tablo gerçek geçmiş token'larla ölçülen kayıpları gösterir. Eğitim kaybı 25. adımda 4,6935, son 25 adımda
ortalama 1,7829 oldu. Kontrol kayıpları rehberin uyumuna dair tutarlı iyileşme göstermedi. Dinleme sayfası
ses üretirken kendi tahminleri üzerinden ilerleyen modelin sonuçlarını gösterir. Her grupta tür, süre ve seed
sabittir. Doğru rehber, diğer kesitin rehberi ve rehbersiz sonuçlar X/Y/Z arasında karıştırılır.

İlk dinlemede kaydedilen altı puanın beşi 1, biri 2. İki doğru rehberli örnek de 1 aldı. İki rehbersiz
örnek yaklaşık −23,7 ve −30,2 LUFS kaldığı için ses seviyeleri karşılaştırmayı zorlaştırdı. İlk puanlar
ve ilk WAV dosyaları saklandı. Dinleme kopyalarının tamamı yaklaşık −16 LUFS düzeyine getirildi. Aynı
üretilmiş token dizileri kullanıldı. Ses düzeyi düzeltmesiyle nota uyumu yeniden ölçülmedi.

Kullanıcı daha sonra geri bildirimini netleştirdi. İlk dinlemede X/Y/Z sesleri duyuluyordu ancak yalnızca uğultu
duydu ve takip edilebilir bir melodi yoktu. Yukarıdaki ses düzeyi ölçümü ayrı bir teknik gözlemdir. İlk pilotun
dinleme sonucu, bu adaptör ve veriyle duyulabilir nota uyumunun gösterilemediğidir.

```
python -X utf8 src/train/train_note_pilot.py
python -X utf8 src/eval/note_pilot_listening.py
python -X utf8 src/eval/listening_server.py --page experiments/nota_rehber_pilot/dinleme/sayfa --out experiments/nota_rehber_pilot/dinleme/puanlar.csv --port 8632
```
