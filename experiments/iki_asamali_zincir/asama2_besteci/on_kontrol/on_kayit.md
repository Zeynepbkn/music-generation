# Aşama 2 ön kontrolü: sesleştirici transpoze ve keskin rulolara dayanıklı mı? (ön kayıt)

- **Tarih:** 4 Aralık 2026.
- **Onay:** Kullanıcı ön kontrolü onayladı. PLAN.md değişiklik günlüğüne işlendi.
- **Kural:** Bu dosya çalıştırmadan önce yazıldı. SHA-256 değeri loga yazılır.

## 1. Amaç

Eğitimsiz bir kontrol. Aşama 1'in eğitilmiş sesleştiricisi (`asama1_seslestirici/checkpoints/best.pt`, EMA) iki tür değiştirilmiş ruloyla çalıştırılır.

İki karar bu kontrolle verilir:
1. **Bestecinin transpozisyon aralığı.** Seçenekler:
   - 12 ton (Polyffusion, ISMIR 2023; FGG, ICML 2025),
   - ±4,
   - ±2 (Maman ve ark., IEEE TASLP 2025: ses tarafında ±2; daha geniş aralık fayda getirmedi).
2. **Besteci keskin (açık/kapalı) nota üretebilir mi?** Yoksa Basic Pitch'in yumuşak rulosunu mu üretmeli?

## 2. Kesitler

- **Parçalar:** Aşama 1'in 99 ölçüm parçası (`asama1_seslestirici/olcumler/olcum_parcalari.json`).
- **Kesim:** Aynı pencere ve aynı kesim (5–25 sn).
- **Ayarlar:** Aynı üretim ayarları: 50 adım, CFG 3.

| Koşul | Girdi rulosu | Tohum |
|---|---|---|
| `taban` | Değiştirilmemiş rulo. Aşama 1'in mevcut `seslestirici` kesitleri yeniden kullanılır | 3000 + k |
| `tekrar` | Değiştirilmemiş rulo, farklı tohum (gürültü bandı için) | 5000 + k |
| `kaydir_-6`, `kaydir_-4`, `kaydir_-2`, `kaydir_+2`, `kaydir_+4`, `kaydir_+6` | Rulo s yarım ses kaydırılır (88 tuş ekseninde). Dışarı taşan satırlar atılır. Boşalan satırlar o rulonun en küçük değeriyle (Basic Pitch tabanı) doldurulur | 3000 + k |
| `keskin` | Rulo 0,3 eşiğiyle 0/1 yapılır | 3000 + k |

Kaydırma ve keskin koşulları, tabanla aynı başlangıç gürültüsünü kullanır. Böylece her kesit kendi tabanıyla eşleşik karşılaştırılır.

## 3. Ölçüler (her kesit)

- **F1:** Kesitin Basic Pitch transkripsiyonu, zamanı doğru biçimde 25 kare/sn'ye ortalanır. Sonra o koşulun kendi girdi rulosuyla karşılaştırılır; ikisi de 0,3 eşiğiyle. Bu, Aşama 1'in `melodi_olc.following` fonksiyonunun aynısı; tek fark, hedefin koşulun rulosu olması.
- **PQ:** Audiobox Aesthetics, `olc.py` ile aynı kurulum.
- **Kroma r:** Raporlanır, karara girmez.

## 4. Karar kuralı

**Gürültü bandı:**
- Her kesit için D_tekrar = tekrar − taban.
- SE = std(D_tekrar) / √99.
- Bant = 2·SE. Bu, yalnızca tohum değişince ortalamanın ne kadar oynadığını gösterir.

**Güvenli koşul:** Bir koşul ancak şu iki şartı birlikte sağlıyorsa "güvenli" sayılır:
- ortalama F1(koşul) ≥ ortalama F1(taban) − 2·SE_F1
- ortalama PQ(koşul) ≥ ortalama PQ(taban) − 2·SE_PQ

**Karar 1, transpozisyon aralığı.** K, {2, 4, 6} içinden şu şartı sağlayan en büyük değer: ±K ve ondan küçük bütün test edilen kaydırmalar güvenli.

| Sonuç | Transpozisyon |
|---|---|
| K = 6 | 12 ton, −5…+6 |
| K = 4 | ±4 |
| K = 2 | ±2 |
| Hiçbiri güvenli değil | Transpozisyon yok |

**Karar 2, rulo biçimi:**
- `keskin` güvenliyse, besteci için keskin nota temsilleri de seçenek olarak açılır.
- Güvenli değilse besteci yumuşak rulo üretmek zorundadır. Bu, mevcut karar.

## 5. Sınırlar

- Ölçüm otomatik; dinleme yok.
- F1, Basic Pitch'in kendi tutarlılığına dayanır.
- Bu kontrol, bestecinin kalitesini değil, sesleştiricinin girdi değişikliğine dayanıklılığını ölçer.
