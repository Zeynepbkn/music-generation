# Teşhis: 1. deneme neden öğrenmedi? (8 Kasım 2026)

## Belirti
2.350 adımdan sonra eğitim kaybı 6,914, validation kaybı 6,925. İkisi de tekdüze tahminin kaybına (ln 1024 = 6,931) eşit.
Gizlenen konumlar için kayıp, seviyenin tamamı gizliyken de (full_mask) aynı (6,917 / 6,918).
Yani model görünen komşu token'ları hiç kullanmıyor. Eski model 2.000. adımda 1. seviyede 6,63'e inmişti.

## Testler

| Script | Soru | Sonuç |
|---|---|---|
| `tek_batch_ezber_testi.py` | Kod doğru mu? Model tek bir batch'i ezberleyebiliyor mu? | Evet: 300 adımda 7,04'ten 4,72'ye indi. Gradyanlar ve kayıp doğru çalışıyor. |
| `yerel_tahmin_probu.py` | 1. ve 2. seviye, 0. seviyenin aynı ve komşu karelerinden (f−1, f, f+1) tahmin edilebiliyor mu? 400 parçayla eğitilen küçük bir MLP, 50 yeni parçada ölçüldü | Hayır: yeni parçalarda 7,14 ve 7,23 nat, tekdüze tahminden kötü (eğitimde 6,42; ezberliyor). |
| `parca_ici_kopya_olcumu.py` | 0. seviyenin iki karelik deseni parçada daha önce geçtiyse, ince seviye o önceki karedekiyle aynı mı? (293 parça) | Karelerin %12'sinde desen daha önce geçmiş. Bunlarda 1. seviye %11,5, 2. seviye %6,7, 3. seviye %4,9 oranında önceki kareyle aynı (şans: %0,1). |

## Sonuç
- İnce seviyelerin bilgisi yerel 0. seviyede değil. Bilgi, **parçanın içindeki tekrarlarda**: model, parçada benzer bir anı bulup oradaki token'ı kopyalayarak tahmin ediyor.
- Bunu yapmak için önce her karenin komşularını okuması gerekiyor (desen eşleştirme). Bunun için de göreli konum bilgisi gerekiyor.
- Soldan sağa modelde nedensel maske bu bilgiyi dolaylı olarak veriyor. Çift yönlü modelde yalnızca öğrenilen mutlak konum vardı; bu hâliyle model bunu öğrenemedi.

## Değişiklik (2. deneme)
- **RoPE** (döner konum kodlaması): dikkat, göreli konuma göre çalışır.
- **Girişte 5 karelik derinlemesine evrişim:** her kare komşularını hemen görür. SoundStorm da aynı nedenle Conformer evrişimleri kullanıyor.
- Başka hiçbir ayar değişmedi. Ön kayıtlı karar kuralı (`../on_kayit_karar_kurali.md`) da değişmedi; özeti aynı kalmalı.
