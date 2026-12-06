# Nota çıkarımı için Basic Pitch alternatifleri

20 Kasım 2026. Amaç, 106 seçilmiş kesitten oluşan 44 dakikalık havuzda sesle hizalanmış nota rehberinin doğruluğunu iyileştirmek. Havuz süresi kaynak ses süresidir. Doğrulanmış etiket süresi ayrıca ölçülür.

| Yöntem | Yayımlanan bulgu | Projeye uygunluk |
|---|---|---|
| YourMT3+ ve MIROS | 2025 AMT Challenge raporunda model varyantı YourMT3-YPTF-MoE-M 0,5938, MIROS 0,5998, Basic Pitch 0,0634 enstrüman duyarlı nota başlangıcı F1 aldı. | Enstrümanlara ayrılmış MIDI, belirgin melodiyi çalan hattı seçmemize yardım edebilir. Yarışma verisi MIDI'den sentezlenen 76 eser ve en çok üç enstrümandan oluşuyordu. Ölçüt aynı zamanda enstrümanı eşleştirdiği için Basic Pitch ile farkı doğrudan yalın nota doğruluğu farkı diye yorumlamamak gerekir. |
| MuScriptor | Gerçek kayıtlar üzerinde yazarların test kümesinde YourMT3+ ile başlangıç F1 32,52, MuScriptor ile 60,4. Ayrı yayımlanmış veri kümelerinde sonuç ölçüte göre değişiyor. | Hazır ağırlıkları yayımlanmış bir çok enstrümanlı aday. Sonuç kendi test kümesine ait. Basic Pitch bu tabloda değerlendirilmedi. |
| MELODIA | Çok sesli sesten baskın melodinin temel frekansını zaman boyunca tahmin eder. | Tek melodik çizgi hedefiyle doğrudan örtüşür. Oktav ve nota zamanları için perde eğrisini nota olaylarına çevirmek ve denetlemek gerekir. |
| GAPS gitar modeli | FrançoisLeduc testinde nota başlangıcı F1 84,8, Basic Pitch 66,1. | Klasik gitar ağırlıklı kayıtlar için uzmanlaşmış aday. Diğer enstrümanlara aktarımı bu sonuçla ölçülmüyor. |
| Harmonica | 2026 ön baskısında Basic Pitch'e göre çeşitli nota ve kare ölçütlerinde daha yüksek sonuçlar bildiriliyor. | Temel referans olarak yararlı. Karşılaştırmada bazı çok enstrümanlı veri kümelerinden ayrı ayrı enstrüman kayıtları kullanılmış. |

Birincil kaynaklar: [2025 AMT Challenge raporu](https://arxiv.org/html/2603.27528v1#S4), [YourMT3+ makalesi](https://arxiv.org/abs/2407.04822), [MuScriptor makalesi](https://arxiv.org/html/2607.08168v1#S4), [MELODIA makalesi](https://mtg.upf.edu/node/2436), [Essentia MELODIA belgeleri](https://essentia.upf.edu/reference/std_PredominantPitchMelodia.html), [GAPS makalesi](https://arxiv.org/html/2408.08653v1), [Harmonica ön baskısı](https://arxiv.org/html/2609.04640v1#S4).

Önerilen karşılaştırma, Basic Pitch ve YourMT3+ ile aynı sekiz seçilmiş kesiti etiketlemek. Klasik ve hafif müzik gibi çizgisi belirgin örneklerle birlikte ilk kontrolde kısmen uyumlu görünen Caz, Ambient ve Elektronik örneklerinden de kesit alınır. Baskın çizgi hedefleniyorsa MELODIA ayrı bir üçüncü adaydır. Enstrümanlı MIDI'den hangi hattın alınacağı dinlemeden önce belirlenir ve kaydedilir.

Orijinal ses, aynı tını ve ses seviyesinde çıkarılmış etiketlerin çalımıyla karşılaştırılır. Ana melodiyi izleme, zamanlama ve fazladan eşlik notaları ayrı değerlendirilir. Elle doğrulanmış birkaç kısa nota dizisi varsa nota ve oktavla birlikte başlangıç ve bitiş hataları da ölçülebilir. Daha yüksek nota sayısı ve zaman kapsamı tek başına tercih ölçütü olarak kullanılmaz. Çıkarıcı seçildikten sonra uygun kesitlerde kullanılabilir süre hesaplanır. Bunlar yalnız veri etiketleme yöntemleridir.
