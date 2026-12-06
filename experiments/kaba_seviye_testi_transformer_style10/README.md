# Kaba seviye testi: Melodiyi RVQ'nun 0. seviyesi mi taşıyor? (eğitim yok)

**Soru:** Kabadan inceye bir Transformer kurmaya değer mi? Böyle bir model önce yalnızca 0. RVQ seviyesini, sonra 1–3. seviyeleri üretir. Kurmadan önce şunu test ediyoruz: Kaba seviye gerçek olduğunda, ince seviyeleri bugünkü Transformer üretse bile melodi korunuyor mu?

**Kurulum** (`src/eval/coarse_level_test.py`, 8 Kasım 2026):
- Model: `transformer_style10` best (44.000. adım). Örnekleme: CFG 3, sıcaklık 1,0, top-k 250. Etiket: parçanın stili.
- Parçalar: 40 validation parçası, her stilden 4 (seed 0). Her parçanın token'larının ortasından 30 sn.
- Üç hâl:
  - `gercek`: 4 seviye de gerçek.
  - `kaba_gercek`: 0. seviye gerçek. 1–3. seviyeleri Transformer üretti; bunun için `generate(..., forced=...)` kullanıldı, 0. seviye zorla gerçek değerde tutuldu.
  - `uretilen`: Bütün seviyeleri Transformer üretti.
- Üçü de renderer ve Vocos'tan geçti.
- `kaba_gercek` hâlinde 1–3. seviyelerin gerçekle örtüşmesi yalnızca %0,2–0,4. Yani ince seviyeler tamamen yeniden üretildi.

**Ölçüm** (`olcumler/ozet.json`, 40 kesit, eşleştirilmiş Wilcoxon):

| | gerçek | kaba gerçek | üretilen |
|---|---|---|---|
| Nota değişimi | 0,232 | 0,226 | 0,220 |
| Ton netliği | 0,188 | 0,167 | 0,210 |
| Sessiz kare oranı | 0,000 | 0,000 | 0,063 |

- **Nota değişimi:** Üç hâl arasında anlamlı fark yok (p ≥ 0,23). Bu 30 sn'lik kesitlerde üretilen müziğin nota değişimi de gerçeğe yakın çıktı. Bu ölçüm burada ayırt edici değil.
- **Ton netliği:** Kaba gerçek, gerçekten düşük (p = 7·10⁻⁶). İnce seviyelerin yeniden üretilmesi tonu bulanıklaştırıyor olabilir.
- **Sessizlik:** Yalnızca tamamen üretilen kesitlerde sessiz bölümler var (%6,3, p = 5·10⁻⁷). Kaba seviye gerçek olunca sessizlik kayboluyor. Yani parçanın genel akışını 0. seviye taşıyor.
- **Ölçümler kararı vermeye yetmiyor.** Karar kör dinlemeyle verilecek.

**Dinleme** (`dinleme/sayfa`, port 8611):
- 20 grup, her stilden 2. Her grupta aynı parçanın üç hâli X, Y ve Z harfleriyle, rastgele sırada.
- Her kesit için soru: "Melodi ne kadar duyuluyor?" (1–5).
- Cevap anahtarı: `dinleme/cevap_anahtari.json`. Puanlar: `dinleme/puanlar.csv`.

**Karar kuralı (dinlemeden önce yazıldı):**
- Kaba gerçek, gerçeğe yakın puan alırsa (fark ≤ 0,5) ve üretilenden belirgin biçimde yüksekse (fark ≥ 1, p < 0,05): Melodiyi 0. seviye taşıyor. Kabadan inceye model kurulur.
- Kaba gerçek, üretilen kadar düşük kalırsa: Melodi ince seviyelerde de taşınıyor. Bu fikir bu hâliyle umut vermiyor.

**Sonuç (8 Kasım 2026; tek dinleyici, 20 grup, 60 kesit):**

| | gerçek | kaba gerçek | üretilen |
|---|---|---|---|
| Melodi puanı (1–5), ortalama | **3,60** | **2,75** | **1,75** |

| Karşılaştırma | Fark | Yüksek / eşit / düşük | p (Wilcoxon) |
|---|---|---|---|
| kaba gerçek − üretilen | **+1,00** | 11 / 5 / 4 | 0,008 |
| kaba gerçek − gerçek | −0,85 | 2 / 4 / 14 | 0,008 |
| üretilen − gerçek | −1,85 | 3 / 0 / 17 | 0,0004 |

- **Karar kuralına göre sonuç kısmi.**
  - Kuralın "üretilenden belirgin biçimde yüksek" koşulu sağlandı: fark +1,0 ve p = 0,008.
  - "Gerçeğe yakın" koşulu sağlanmadı: fark 0,85, tolerans 0,5'ti.
- **Yorum:** Gerçek ile üretilen arasındaki 1,85 puanlık melodi kaybının yaklaşık **%54'ü** (1,0 puan) 0. seviyede. Kalan **%46'sı** (0,85 puan), ince seviyeler kaba seviyeye rağmen yeniden üretilince kayboluyor. Bu kayıp, ölçümde görülen ton netliği düşüşüyle uyumlu.
- **Sonuç:** Kabadan inceye yönü işe yarar, ama yalnızca 0. seviyeyi iyileştirmek yetmez. İnce seviyeleri üreten aşamanın da daha iyi olması gerekiyor.
  - Bugünkü model ince seviyeleri soldan sağa üretiyor; her karede kaba seviyenin yalnızca geçmişini görüyor.
  - İki aşamalı bir tasarımda ikinci aşama, kaba seviyenin **bütününü** (geçmiş ve gelecek) görerek ince seviyeleri doldurabilir. SoundStorm ve MaskGIT türü çift yönlü modeller böyle çalışıyor.
- **Ölçümler kulağı izlemedi:** 60 kesitte melodi puanı ile ölçümler arasındaki ilişki zayıf ve anlamsız çıktı. Nota değişimi için ρ = 0,09 (p = 0,49), ton netliği için ρ = 0,12 (p = 0,37). Bu ölçümler 50 kesitlik B9 testinde ve 30 kesitlik yeni kesit testinde melodiyi izlemişti, ama bu kurulumda (30 sn, Vocos, stil koşullu) izlemedi. Bu deneyde karar yalnızca dinlemeye dayanıyor.
- **Sınırlılık:** Tek dinleyici ve 20 grup. Farklar tutarlı yönde, ama stil bazında yorum yapmaya yetmiyor.
