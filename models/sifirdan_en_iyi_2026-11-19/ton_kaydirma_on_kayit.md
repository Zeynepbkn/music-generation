# Ön kayıt: ton kaydırma (yalnızca train) için karar kuralı

**Yazıldığı an:** 18 Kasım 2026, iki eğitim de başlamadan önce. Hiçbir eğitim sonucu (kayıp eğrisi, ölçüm, dinleme) görülmeden yazıldı.

**Kanıt:** Bu dosyanın SHA-256 özeti iki eğitimin de `train.log` dosyasına başlangıçta yazılır (`preregistration ... sha256=...`). Sonradan dosyada tek bir harf değişirse özet tutmaz. Kontrol için:

```
python -c "import hashlib;print(hashlib.sha256(open('experiments/transformer_style10_ton_kaydirma/on_kayit_karar_kurali.md','rb').read()).hexdigest())"
```

## Soru

Train parçalarının ton kaydırılmış kopyaları (Rubber Band, kaynak örnekleme hızında, k = −2, −1, +1, +2) Transformer eğitimine eklenirse validation kaybı düşer mi, üretilen müzikte melodi daha iyi duyulur mu?

## Karşılaştırılan modeller

| Ad | Deney | Fark |
|---|---|---|
| taban | `transformer_style10_veri3001` | `transformer_style10` ayarları, güncel train seti (3.001 parça) |
| aday | `transformer_style10_ton_kaydirma` | taban + `pitch_shift` (pencerelerin ~%50'si orijinal, ~%12,5'i her kopyadan) |

- İkisinde de seed 0, `max_steps` 100.000, `patience` 8. Diğer bütün ayarlar aynı (`config.yaml` dosyaları yalnızca `pitch_shift` bloğunda farklı).
- İki modelden de `best.pt` (en düşük validation kaybı) kullanılır.
- Validation kaybı iki modelde de yalnızca orijinal (kaydırılmamış) validation token'larıyla ölçülür. Test seti kullanılmaz.

## Örnekleme ayarları (değiştirilmeyecek)

CFG 3, sıcaklık 1,0, top-k 250. Bunlar `transformer_style10` ile aynı. Sonuç olumsuz çıkarsa yapılacak bir ayar taraması "keşif amaçlı" diye ayrıca etiketlenir ve bu kararı değiştirmez.

## Ölçütler

1. **Asıl ölçüt A, validation kaybı:** `best.pt`'nin toplam validation kaybı. Fark: aday − taban (nat). Seviye başına kayıplar da raporlanır.
2. **Asıl ölçüt B, kör dinleme:**
   - 40 grup, stil başına 4 grup. Her grupta aynı stil koşuluyla iki modelin ürettiği birer kesit, X/Y harfleriyle rastgele sırada.
   - Kesit: 30 sn, renderer (seed 0) + Vocos, ses yüksekliği eşitlenmiş (−20 LUFS).
   - Üretim seed'leri iki model için aynı: grup n için seed n.
   - Soru: "Melodi ne kadar duyuluyor?" 1–5. Ölçek önceki testlerle aynı. Tek dinleyici.
   - Analiz: her grupta aday − taban farkı; ortalama ve eşleştirilmiş Wilcoxon testi (iki yönlü).
3. **İkincil ölçütler (karara girmez, raporlanır):**
   - `transformer_diagnostics.py --wavs-per-style 4`: nota değişimi ile ton netliği birlikte, sessizlik oranı;
   - ezberleme (B8): üretimlerin train'e en yakın komşu benzerliği.

## Karar kuralı

| Sonuç | Karar |
|---|---|
| A: aday en az 0,02 nat daha düşük **ve** B: aday − taban ortalaması > 0, p < 0,05 | **İşe yaradı.** Ton kaydırma bundan sonraki Transformer eğitimlerinde varsayılan olur |
| A sağlanıyor, B sağlanmıyor | **Kısmi.** Ton kaydırma tutulur (maliyeti yok), ama melodinin iyileştiği iddia edilmez |
| A sağlanmıyor (fark −0,02 ile +0,02 arası ya da aday daha kötü) | **İşe yaramadı.** Ton kaydırma bırakılır. Sıradaki deney Ç9 (dropout 0,2). B yine raporlanır |
| Aday en az 0,02 nat daha **kötü** ve B < 0 | Ayrıca not edilir: kopyalar zarar veriyor |

Bir eğitim yarıda kalırsa `last.pt`'den devam ettirilir; bu karar kuralını değiştirmez.
