# Birlikte melodik kaynak seçimi

19 Kasım 2026. Kullanıcı, metadata yerine farklı türlerdeki sesleri dinleyerek nota çıkarımına uygun kayıtları
seçmeyi önerdi. İlk liste mevcut eğitim verisinden 10 tür × 2 parça × yaklaşık 15 saniye olarak hazırlandı.
Yeni dış kaynak indirilmedi; orijinal veri seti ve mühürlü validation/test ayrımları değiştirilmedi.

Bu bir model karşılaştırması değildir. Dinlenenler yalnız gerçek kaynak kayıtların temizlenmiş kesitleridir.
Seçim, nota etiketlerinin doğru olduğunu veya pYIN'ın bu kesitlerde çalışacağını henüz göstermez.

## Seçim

`src/data/curate_melody_sources.py`: mevcut train kayıtlarını az sayıda enstrüman etiketi ve melodik
enstrüman etiketleriyle ön sıralar; bunlar yalnız aday bulma sezgileridir. Tür başına iki farklı parça ve
listenin tamamında farklı sanatçılar seçilir. Benzer sıradaki adaylarda farklı enstrüman etiketi bileşimleri
tercih edilir. Önceki beş klasik nota denetimi örneği tekrarlanmaz. Ön sıralama insan dinlemesinin yerine geçmez.
Metadata etiketi solo kayıt, monofoni veya ana melodi kanıtı değildir.

Kesitler aynı `load_clean` işlemiyle okunur, temizlenmiş zaman çizelgesinde orta noktadan token sınırına
hizalanır. Her kaynakta 7 konumlu mel eşleşmesi kontrol edilir. Sesler -20 LUFS hedefine eşitlenir ve gerekirse
tepe sınırlaması uygulanır. Kaynak konumu ve ses hash'i manifestte saklanır; anotasyon kimlikleri ses hash'ini içerir.

## İnsan seçimi

- **Uygun — melodi belirgin:** eşliği az, tek bir melodik çizginin notaları rahatça takip ediliyor.
- **Emin değilim:** çizgi kısmen belirgin veya birden fazla ses karışıyor; otomatik kabul edilmez.
- **Uygun değil:** belirgin melodi yok veya nota çıkarımı için fazla karışık.
- İsteğe bağlı not: baskın enstrüman, temiz zaman aralığı, vokal, şüphe vb.

Enstrüman etiketleri dinleme sırasında gösterilmez; kullanıcının duyduğunu serbestçe belirtmesi amaçlanır.
Tür bilgisi yalnız örnek çeşitliliğini göstermek içindir. Müzik zevkinden çok nota çıkarımına uygunluk değerlendirilir.
Seçimler tarayıcıda ve sunucunun `secimler.csv` dosyasında saklanır; CSV indirme seçeneği de vardır.

## Çalıştırma

```
python -X utf8 src/data/curate_melody_sources.py --per-style 2
python -X utf8 src/eval/listening_server.py --page experiments/melodi_kaynak_secimi/tur_basina_2/sayfa --out experiments/melodi_kaynak_secimi/tur_basina_2/secimler.csv --port 8627
python -X utf8 src/data/curate_melody_sources.py --per-style 2 --analyse
```

Sayfa: http://localhost:8627/ . `--per-style 1` ayrı bir klasöre 10 kesitlik daha kısa liste hazırlar.

Analiz kısmi seçimle de çalışır; cevapsızlar reddedilmiş sayılmaz. `approved_clips.csv` yalnız açıkça uygun
seçilenleri, `uncertain_clips.csv` belirsizleri içerir. Kaynak parça/tür/zaman ve kullanıcı notu korunur.
`notes_human_verified=false`: kaynak seçim onayı, otomatik nota etiketinin onayı değildir.
Sonraki adım yalnız kabul edilen kesitlerde nota çıkarımı ve orijinalle karşılaştırma; yeni eğitim otomatik başlamaz.

## İkinci liste

İlk listenin tamamı değerlendirildi: 20 kesitten 15 uygun, 5 uygun değil. Sonuçlar
`tur_basina_2/selection_summary.json` ve `approved_clips.csv` dosyalarında; ilk puanlar korunuyor.

Kullanıcının daha fazla aday isteğiyle ikinci liste: 10 tür × 3 yeni kayıt = 30 kesit, her biri ~15 saniye.
Önceki kaynak seçim manifestlerindeki bütün parçalar dışlanır; önceki klasik nota denetimindeki beş parça da
yeniden kullanılmaz. Yeni listenin kendi içinde 30 farklı parça ve sanatçı vardır.

```
python -X utf8 src/data/curate_melody_sources.py --round 2 --per-style 3
python -X utf8 src/eval/listening_server.py --page experiments/melodi_kaynak_secimi/liste_2_tur_basina_3/sayfa --out experiments/melodi_kaynak_secimi/liste_2_tur_basina_3/secimler.csv --port 8628
python -X utf8 src/data/curate_melody_sources.py --round 2 --per-style 3 --analyse
```

İkinci sayfa: http://localhost:8628/ . Yeni oluşturma komutu var olan manifestin üstüne yazmayı reddeder;
başka adaylar için yeni liste numarası kullanılır. Onay yalnız dinlenen kesit içindir; parçanın tamamında
aynı açıklıkta melodi olduğu varsayılmaz. 15 kesitlik ilk onay havuzu nota çıkarımı için bir başlangıçtır;
geniş kapsamlı eğitime yeterli veri bulunduğu anlamına gelmez.
