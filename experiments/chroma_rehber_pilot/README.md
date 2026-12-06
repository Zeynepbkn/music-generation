# Kroma rehberli ilk aşama pilotu

19 Kasım 2026. Kullanıcının mevcut veriden melodik rehberle koşullama pilotunu uygulama isteğiyle kuruldu.

Bu model yeni bir besteci değildir. Kendi sıfırdan eğittiğimiz `transformer_style10_ton_kaydirma/best.pt`
ağırlıklarına, açık kroma rehberini okuyan küçük bir adaptör ekler. Temel Transformer, VQ-VAE, renderer ve
Vocos dondurulur. İlk aşamada yalnız adaptörün 240.384 parametresi eğitilir.

## Veri

Mevcut `tracks.csv`: 3.001 train, 299 validation. Test kullanılmaz. Ham ses, projenin mevcut `load_clean`
işlemiyle okunur; yeniden sessizlik kırpma zaman çizelgesinin önbellekteki mel ile aynı olması zorunludur.
Her kayıtta 7 noktada mel eşleşmesi (en çok 0,2 dB) ve token/kroma uzunluğu kontrol edilir.

Rehber `data/cache/chroma_wave_v1/<track_id>.npy`, şekil `(token_frames, 13)`: normalize 12 kroma sınıfı ve
etkinlik. FFT 4096, hop 256, her 4 karede ortalama, A440 sabit tuning. 65,4–2093 Hz bandı kullanılır.
Bu yaklaşık tonal rehberdir; baskın ana melodinin veya MIDI notalarının doğrulanmış transkripsiyonu değildir.
Tüm rehberler orijinal kayıtlardan, ton kaydırma kapalı. Kaynak dosyaları ve eski token'lar değiştirilmez.

Önbellek devam edebilir; şema ve kaynak boyut/mtime kontrol edilir. Sayısal ve hizalama hatası varsa eğitim başlamaz.
Veri raporu `data/cache/chroma_wave_v1/report.csv`, tam veri özeti `summary.json`; 20 kayıtlık teknik ön izleme
ayrı `report_preview.csv` ve `summary_preview.json` dosyalarındadır.

## Model ve eğitim

Adaptör, rehber özelliklerini ve konumlarını okuyup orta Transformer katmanından sonra bir ek çıktı üretir.
Gecikmeli 4 RVQ hedefinin farklı kareleri yerel rehberle eşleştirilir; çapraz dikkat tam bilinen rehberi okuyabilir.
Gelecekteki rehberi görmek bu koşullu görevin tanımıdır; gelecekteki akustik hedef token'ları modele verilmez.
Sıfır başlatılmış çıktı projeksiyonu başlangıçta tabanla eşitlik sağlar. Rehbersiz yol eğitilmiş adaptörde bile
eski dondurulmuş tabanla aynıdır; böylece değişen temel ağırlıklar karşılaştırmayı karıştırmaz.

2.000 adım, batch 4, 256 sütun (~12 sn), yeni adaptör LR 0,001, 100-adım warmup ve cosine düşüş.
Eski modelin 47,6 saniyelik tam doğrulamasıyla pilotun küçük pencere/20 parça loss'u doğrudan kıyaslanamaz.
Her stilden seed 19 ile iki sabit validation parçası; doğru rehber, eşleşmeyen rehber ve taban kaybı raporlanır.
Checkpoint yalnız adaptör ve optimizer'ı saklar; değişmeyen tabana yol + SHA-256 ile bağlıdır. Atomik dosya
değiştirme kullanılır. Ayrı iki-adımlık `chroma_rehber_teknik` çalışması gerçek model/GPU yolunu kontrol eder;
melodik başarı iddiası değildir.

## Çalıştırma ve izleme

```
python -X utf8 src/eval/check_chroma_pilot.py
python -X utf8 src/data/export_chroma_guides.py --workers 2
python -X utf8 src/train/train_chroma_pilot.py --smoke
python -X utf8 src/train/run_chroma_pilot.py --wait-for-guides
```

Son komut, ayrı çalışan tam rehber dışa aktarımını bekler. Veri doğrulanınca eğitim, ardından dinleme kesitleri
otomatik üretilir. Uzun tam eğitim veya ikinci aşama nota planlayıcı otomatik başlatılmaz.

- `durum.json`: aşama ve hata durumu.
- `pipeline.log`: eğitim ve ses üretimi konsol kaydı.
- `train.log`: 2.000-adımlık eğitim ilerlemesi; veri tamamlandıktan sonra oluşur.
- `validation_history.json`: destek ölçümleri.
- `training_finished.json`: eğitim tamamlanma kaydı.
- `dinleme/hazir.json`: seslerin gerçekten tamamlandığını gösterir.
- `http://localhost:8625/`: hazırlık sırasında durum sayfası, sesler tamamlanınca kör dinleme.

Hazırlıkta test kaydı değiştirilmez; yeni deney ana uygulamanın otomatik model listesine girmez. Başarı
kanıtlanmadan mevcut kullanıcı modelinin yerine konmaz. CPU önbelleği `data/cache/numba` altında tutulur.

## Kontroller

`check_chroma_pilot.py` şu davranışları sınar: saf Do/Sol sinüslerinden doğru kroma sınıfı, sınır karelerinde
gecikme eşleşmesi, başlangıçta tabana eşitlik, yalnız adaptörün gradyan alması, temel ağırlıkların değişmemesi,
gelecekteki akustik token'lardan sızıntı olmaması, adaptörün farklı rehberlere tepki verebilmesi ve rehbersiz
üretimin eski üretimle aynı seed'de birebir eşleşmesi.

## Dinleme ve karar

Ön kayıt: `on_kayit_karar_kurali.md`; hash eğitim log'una yazılır. 20 grup × 3 kesit: aynı renderer + Vocos'tan
gerçek token referansı, dondurulmuş tabanın bağımsız üretimi, rehberli adaptörün üretimi. Her kesit ~10 sn;
üretimlere gerçek akustik token veya kopyalanmış başlangıç verilmez. Bilinen tam kroma rehberi ayrıca verilir.

Dinleme bitince:

```
python -X utf8 src/eval/chroma_pilot_listening.py --analyse
```

Eksik puanla analiz yapılmaz. Melodi puanı farkı en az +0,5 ve Wilcoxon p<0,05 ise, gerçek referans ortalaması
en az 3 olması koşuluyla pilot geçer. Aynı validation parçaları geliştirmede kullanılmıştır; sonuç bağımsız
test başarısı olarak sunulmaz. Kroma uyumu sadece destek ölçümüdür. Pilot başarılı olsa bile bu, türden
rehbersiz özgün melodi besteleme başarısını kanıtlamaz.

## Tamamlanan pilotun sonucu

20 grubun 60 puanı tamamlandı. `python src/eval/chroma_pilot_listening.py --analyse` çıktısı
`dinleme/sonuc.json` dosyasındadır.

| Yol | Ortalama melodi puanı |
|---|---:|
| Gerçek token referansı | 4,00 |
| Taban model | 2,05 |
| Kroma rehberli adaptör | 2,05 |

Rehberli − taban = 0,00; iki yönlü eşleştirilmiş Wilcoxon p=1,00. 4 grupta rehberli yüksek,
12 grupta eşit, 4 grupta düşük. En az 3 puan alan üretimler tabanda 8/20, rehberlide 7/20.
Gerçek referans ortalaması geçerlilik koşulunu sağladı; asıl +0,5 puan ve p<0,05 geçiş koşulu sağlanmadı.

**Karar: bu sabit-taban, 2.000-adımlık kroma adaptörünün melodiyi iyileştirdiği doğrulanmadı.**
İkinci aşama planlayıcıya veya uzun eğitime otomatik geçiş yok.

Pilot validation kaybı 5,26785 (taban) → 5,23442 (doğru rehber) oldu; eşleşmeyen rehberle 5,29629.
Bu, rehberin token tahminlerini etkilediğine dair destek bulgusudur, iyi melodi ürettiğinin kanıtı değildir.
Kontrol yalnız 12-sınıflı kroma, dondurulmuş taban ve küçük bir adaptörü sınadı; ana melodi notası,
oktav/süre/onset rehberi veya daha kapsamlı koşullu eğitimin yararsız olduğunu kanıtlamaz. Daha uzun eğitim
ile düzeleceği de bu sonuçtan çıkarılamaz. Tek dinleyici ve 20 grup nedeniyle eşdeğerlik iddiası yapılmaz.
