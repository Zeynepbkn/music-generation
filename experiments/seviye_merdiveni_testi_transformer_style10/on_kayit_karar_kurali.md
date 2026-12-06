# Ön kayıt: seviye merdiveni testi (eğitim yok)

**Yazıldığı an:** 16 Kasım 2026, kesitler üretilmeden ve dinlenmeden önce.

**Kanıt:** Bu dosyanın SHA-256 özeti, kesitler üretilirken `uretim.log` dosyasının ilk satırına yazılır. O andan sonra dosya değiştirilmez.

## Soru

0. seviye gerçekken melodi puanı 3,58'den 2,45'e düşüyor (`../asama2_nedensel_ince_seviye_modeli/dinleme/sonuc.json`). Bu 1,1 puan:

1. hangi ince seviyenin üretilmesinden geliyor (1., 2. ya da 3.)?
2. üretilen ince seviyeler hiç eklenmese daha mı az olurdu?

## Neden bu soru?

- İnce seviyeleri daha iyi tahmin eden iki model denendi; ikincisi validation kaybını 0,3–0,4 nat düşürdü ama kulakta fark çıkmadı (yeni − eski = −0,05, p = 0,83).
- İnce seviyelerin kaybı 5,0–5,7 nat (en kötü değer 6,93), doğruluk %7. Yani bu seviyeler neredeyse rastgele örnekleniyor.
- Bu yüzden şüphe modelin kalitesinden iş bölümüne kaydı: ince seviyeleri token token örneklemek yerine renderer'a bırakmak gerekebilir. Bu test o kararı eğitim yapmadan sınar.

## Kesitler

- Validation setinden her stilden 2 parça (20 parça), `random.Random(2)` ile, parçalar track_id'ye göre sıralandıktan sonra seçilir.
- Dışarıda tutulanlar: kaba seviye testinin 40 parçası, 2. aşama testinin 40 parçası, eğitim örneği olarak kullanılan 4 validation parçası.
- Her parçanın token'larının ortasından 30 sn. Hepsi `renderer_flow_main` ve `vocos_main`'den geçer.
- Üreten model: `transformer_style10` best, CFG 3, sıcaklık 1,0, top-k 250, `generate(forced=...)`.

| Kod | Hâl | Gerçek seviyeler | Üretilen seviyeler |
|---|---|---|---|
| G | gerçek | 0, 1, 2, 3 | — |
| C | 3. seviye üretilmiş | 0, 1, 2 | 3 |
| B | 2–3. seviye üretilmiş | 0, 1 | 2, 3 |
| A | 1–3. seviye üretilmiş | 0 | 1, 2, 3 |
| E | yalnız kaba | 0 | hiçbiri: renderer'a yalnızca 0. seviye verilir |

## Dinleme

- 20 grup, her grupta beş hâl harflerle rastgele sırada. Tek dinleyici.
- Soru ve ölçek önceki testlerle aynı: 1–5 melodi puanı.
- Destek ölçümleri dinleme bitene kadar dinleyiciye söylenmez.

## Analiz

Eşleştirilmiş Wilcoxon testi (iki yönlü), 20 grup. "Anlamlı" = fark en az 0,5 puan ve p < 0,05.

**Geçerlilik koşulu:** G − A anlamlı olmalı. Değilse test bir şey söylemez; sonuç "geçersiz" yazılır.

**Karar 1: hangi basamak?** Basamaklar: A → B (1. seviye gerçek oldu), B → C (2. seviye), C → G (3. seviye).

| Sonuç | Yorum | Sonraki adım |
|---|---|---|
| Yalnızca A → B anlamlı | Kayıp 1. seviyede | Transformer 0–1. seviyeyi üretir; renderer yalnızca 0–1. seviyeyle yeniden eğitilir |
| B → C ya da C → G anlamlı | Kayıp daha ince seviyelerde de var | Renderer hangi seviyeye kadar gerçek token gerekiyorsa o kadarıyla yeniden eğitilir; kalan seviyeler token olarak üretilmez |
| Hiçbir basamak tek başına anlamlı değil | Kayıp seviyelere yayılmış | Karar 2'ye bakılır |

**Karar 2: üretilen ince seviyeler işe yarıyor mu?** E − A:

| Sonuç | Yorum |
|---|---|
| E − A ≥ +0,5 ve p < 0,05 | Üretilen ince seviyeler zarar veriyor. İnce seviyeler token olarak üretilmemeli. |
| E − A ≤ −0,5 ve p < 0,05 | Bu renderer ince seviyeler olmadan çalışamıyor. Renderer yeniden eğitilmeden hüküm verilemez. |
| Diğer | Üretilen ince seviyelerin faydası gösterilemedi. |

**E'nin sınırı:** Renderer hiçbir zaman yalnızca 0. seviyeyle eğitilmedi. Bu yüzden E, 0. seviyeyle eğitilmiş bir renderer'ın yapabileceğinin alt sınırıdır. E'nin yüksek çıkması güçlü kanıttır; düşük çıkması kanıt değildir.

## Bu testin söylemeyeceği

- 0. seviyenin üretilmesinden gelen kayıp (tam üretimde 2,75 → 1,75). O, veri miktarı ve model boyutuyla ilgili ayrı bir sorudur.
- Token temsilinin tavanı (gerçek token'lar 3,58 alıyor, 5 değil).
- Sıcaklık gibi örnekleme ayarları. Hepsi 1,0'da sabit.
