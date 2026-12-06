# Ön kayıt eki: model değişti, karar kuralı değişmedi

**Yazıldığı an:** 9 Kasım 2026, bu modelin eğitimi başlamadan önce.

**Kanıt:** Bu dosyanın ve asıl ön kaydın SHA-256 özetleri eğitim başlarken `train.log`'a yazılıyor.

## Asıl ön kayıt

`experiments/asama2_ince_seviye_modeli/on_kayit_karar_kurali.md`, sha256 `ad619ec48c836699809120e7a226af285af297c8556b3ae2e0c6536e7426e55b`.

Bu dosya iki eğitimin log'unda da aynı özetle duruyor. Değiştirilmedi ve değiştirilmeyecek.

## Neden ek gerekti?

- Çift yönlü maskeli model, eğitimden önce yazılan ara kontrolü geçemedi: 10.000. adımda 1. seviye kaybı 6,697'ydi, eşik 6,5'ti.
- Kurala uyularak o tasarım bırakıldı. Ayrıntılar: `experiments/asama2_ince_seviye_modeli/README.md`, "Denemeler".
- Asıl ön kayıt "yeni" modeli o tasarım olarak tanımlıyordu. Bu ek yalnızca o tanımı günceller.

## Değişen tek şey: "yeni" modelin tanımı

| | Asıl ön kayıtta | Bu ekle |
|---|---|---|
| yeni | `asama2_ince_seviye_modeli` best, maskeli doldurma (adımlar 16/8/4, sıcaklık 1,0, top-k yok, CFG 1) | `asama2_nedensel_ince_seviye_modeli` best (validation kaybına göre). Soldan sağa üretim; CFG 3, sıcaklık 1,0, top-k 250 |

- Örnekleme ayarları "eski" modelinkiyle aynı seçildi. Böylece iki model arasındaki fark yalnızca tasarımda kalıyor.
- Maskeli modelin adım ayarları bu modele uygulanamıyor.
- Bu ayarlar da dinleme sonucuna göre değiştirilmeyecek.

## Değişmeyenler

Test parçaları, üç hâl (gercek / eski / yeni), dinleme soru ve ölçeği, analiz ve karar kuralı aynen geçerli:

| Sonuç | Karar |
|---|---|
| yeni − eski ≥ +0,5 ve p < 0,05 | Başarılı. 1. aşamaya geçilir. |
| yeni − eski ≤ −0,5 ve p < 0,05 | Daha kötü. Tasarım gözden geçirilir. |
| Diğer bütün durumlar | Fark gösterilemedi. Durulur, nedeni incelenir. |

- Eğitim sırasında örnek olarak kullanılan 4 validation parçası aynı (aynı seed ve stiller). Bu yüzden test parçaları da aynı kalıyor.
- Ara kontrol yok. Eğitim, eski modeldeki gibi validation kaybına göre erken durdurmayla biter.
