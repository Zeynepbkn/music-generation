# Ön kayıt: zamanla hizalı kroma koşullu pilot

19 Kasım 2026; yeni adaptörün eğitimi ve çıktıları görülmeden yazıldı.

Amaç, kendi eğittiğimiz 100.000-adım Transformer'a verilen kroma rehberinin duyulabilir melodiyi iyileştirip
iyileştirmediğini sınamak. Kroma ana melodinin tam transkripsiyonu değildir. Bu görev türden bağımsız besteleme
değil, verilen zamansal müzikal rehberle koşullu üretimdir.

- Yalnız mevcut orijinal train sesleriyle eğitim; validation ayrımı korunur, test kullanılmaz.
- Rehber, mevcut temizleme işlemiyle okunmuş dalga biçiminden: FFT 4096, hop 256, 65,4–2093 Hz,
  12 kroma sınıfı + etkinlik; her 4 mel karesi bir token karesine ortalanır. Tuning sabit A440.
- Her parçada rehber ve token uzunluğu eşit olmalı; 7 konumda temiz sesin mel'i eski mel önbelleğiyle
  en çok 0,2 dB farklı olabilir. Başarısız kayıtla eğitim başlamaz.
- Temsil ve sentez zinciri aynı; taban Transformer tamamen sabit. Yalnız yeni kroma adaptörü eğitilir.
  Adaptör çıkışı sıfır başlatılır; başlangıçta eski modele sayısal eşitlik kontrol edilir.
- Bütçe: 2.000 adım, batch 4, 256 sütun; hiperparametre taraması yok. Ayrı 2-adım teknik çalışma başarı
  değerlendirmesine girmez. Ayrı küçük pilotun loss'u eski tam validation loss'uyla doğrudan karşılaştırılmaz.
- Validation: seed 19 ile her stilden 2 sabit parça, orta pencere; doğru rehber, eşleşmeyen rehber ve adaptör
  devre dışı taban birlikte raporlanır. En düşük rehberli validation kaybı olan eğitilmiş adaptör dinlenir.
- Üretim: aynı 20 validation parçasının ilk ~10 saniyelik rehberi; CFG 3, sıcaklık 1, top-k 250, seed grup
  numarası. Gelecekteki kroma bilinen koşuldur; hiçbir gerçek akustik token üretime verilmez.
- Kör dinlemede her grupta gerçek token'lardan yeniden oluşturma, adaptör kapalı taban ve rehberli üretim
  rastgele X/Y/Z sırasıyla yer alır. Hepsi aynı renderer + Vocos; -20 LUFS hedefi ve tepe sınırlaması.
- Asıl ölçüt: 1–5 melodi duyulabilirliği. Pilot geçişi için rehberli–taban ortalaması en az +0,5 ve iki yönlü
  eşleştirilmiş Wilcoxon p<0,05 olmalı. Bu pratik eşik pilot tasarım tercihidir; güç analizi sonucu değildir.
- Gerçek referans ortalaması 3'ün altındaysa dinlemenin geçerliliği sorgulanır; otomatik başarı ilan edilmez.
- Tonal rehbere uyum ve token kaybı destek ölçütüdür; tek başına başarı kararı verdirmez.
- Başarılı olsa bile yalnız koşullu görev için bulgu sayılır; nota planlayıcı veya uzun eğitim kendiliğinden
  başlatılmaz. Başarısızlık tüm melodi koşullama yöntemlerini çürütmez; bu sabit-taban adaptörünü sınırlar.
