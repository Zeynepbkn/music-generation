# Ön kayıt: 2. aşama (ince seviye modeli) için karar kuralı

**Yazıldığı an:** 8 Kasım 2026, eğitim başlamadan önce. Hiçbir sonuç (kayıp eğrisi, ölçüm, dinleme) görülmeden yazıldı.

**Kanıt:** Bu dosyanın SHA-256 özeti, eğitim başlarken `train.log`'un ilk satırlarına saat damgasıyla yazılıyor (`preregistration ... sha256=...`). Sonradan dosyada tek bir harf bile değişirse özet tutmaz. Kontrol etmek için:

```
python -c "import hashlib;print(hashlib.sha256(open('experiments/asama2_ince_seviye_modeli/on_kayit_karar_kurali.md','rb').read()).hexdigest())"
```

## Soru

0. seviye gerçekken 1–3. seviyeleri **çift yönlü** bir model doldurursa, melodi bugünkü soldan sağa modelden daha iyi korunur mu?

Dayanak: `experiments/kaba_seviye_testi_transformer_style10/README.md`. Gerçek 0. seviye verildiğinde bugünkü model 2,75 aldı, gerçek ise 3,60. Aradaki 0,85 puan ince seviyelerin üretiminde kayboluyor.

## Karşılaştırılan modeller

| Ad | Model | Örnekleme ayarları (değiştirilmeyecek) |
|---|---|---|
| eski | `transformer_style10` best (44.000. adım), `generate(..., forced=0. seviye)` | CFG 3, sıcaklık 1,0, top-k 250 (kaba seviye testiyle aynı) |
| yeni | `asama2_ince_seviye_modeli` best (validation kaybına göre seçilir) | adımlar 16/8/4, sıcaklık 1,0, top-k yok, CFG 1 (`configs/fine_filler.yaml`) |

Örnekleme ayarları dinleme sonucuna göre **ayarlanmayacak**. Sonuç olumsuz çıkarsa yapılacak bir ayar taraması "keşif amaçlı" diye ayrıca etiketlenecek ve bu kararı değiştirmeyecek.

## Test parçaları

- Validation setinden her stilden 4 parça (40 parça), `random.Random(1)` ile, parçalar track_id'ye göre sıralandıktan sonra seçilir.
- Dışarıda bırakılanlar:
  - kaba seviye testinin 40 parçası (`experiments/kaba_seviye_testi_transformer_style10/olcumler/kesitler.csv`), çünkü dinleyici bunları duydu;
  - eğitim sırasında dinleme örneği olarak kullanılan 4 validation parçası.
- Her parçanın token'larının ortasından 30 sn.
- Üç hâl: **gercek** (4 seviye gerçek), **eski** (0. seviye gerçek, 1–3 eski model), **yeni** (0. seviye gerçek, 1–3 yeni model). Üçü de renderer (seed 0) ve Vocos'tan geçer, ses yüksekliği eşitlenir (−20 dB).

## Asıl ölçüt: kör dinleme

- 40 grup, her grupta üç hâl X/Y/Z harfleriyle rastgele sırada. Tek dinleyici.
- Soru: "Melodi ne kadar duyuluyor?" 1–5. Ölçek kaba seviye testindekiyle aynı.
- Analiz: Her grupta `yeni − eski` farkı; ortalama ve eşleştirilmiş Wilcoxon testi (iki yönlü).

| Sonuç | Karar |
|---|---|
| Ortalama fark ≥ +0,5 ve p < 0,05 | **Başarılı.** 2. aşama melodiyi daha iyi koruyor. 1. aşamaya geçilir. |
| Ortalama fark ≤ −0,5 ve p < 0,05 | **Daha kötü.** Tasarım gözden geçirilir; 1. aşamaya geçilmez. |
| Diğer bütün durumlar | **Fark gösterilemedi.** 1. aşamaya geçilmeden durulur, nedeni incelenir. |

Ek olarak raporlanacak, ama kararı değiştirmeyecek:
- `yeni − gercek` farkı (yeni model tavana ne kadar yaklaştı);
- stil bazında ortalamalar (stil başına 4 grup, istatistiksel karar için yetersiz).

## Destek ölçümleri (karar vermez)

Kaba seviye testinde ölçümler kulağı izlemedi (ρ ≈ 0,1). Bu yüzden yalnızca destek bilgisi:
- **log-STFT uzaklığı:** eski ve yeni hâlin sesi ile gercek hâlin sesi arasında (çözünürlükler 512/128, 1024/256, 2048/512). Beklenti: yeni < eski.
- **Ton netliği** (`chroma_clarity`) ve **nota değişimi** (`pitch_change`), `src/eval/audio_measures.py`.
- **Gerçek token'la örtüşme:** 1–3. seviyelerde gerçekle aynı token oranı (bilgi amaçlı; kaba seviye testinde eski model %0,2–0,4).

## Bilinen karışıklık (confound)

Yeni model 2.635 parçalık büyüyen train setiyle eğitiliyor, eski model 2.310 parçayla eğitilmişti (+%13 veri). Yarı veri deneyinde (`transformer_style10_yari_veri`) veri miktarının melodi ölçümlerine etkisi küçük çıkmıştı. Yine de bir fark çıkarsa makalede "mimari + %13 veri" diye yazılacak; mimarinin tek başına etkisini söylemek için eski modelin yeni veriyle yeniden eğitilmesi gerekir.
