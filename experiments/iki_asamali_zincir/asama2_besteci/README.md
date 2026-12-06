# Aşama 2: besteci (stil → nota) ve bütün zincirin testi

- **Plan:** `../PLAN.md` §5 ve değişiklik günlüğü (4 Aralık 2026).
- **Ön kayıt:** `on_kayit_karar_kurali.md`. SHA-256 değeri eğitim loguna yazılır.
- **Ön kontrol:** `on_kontrol/`. Sonuç: transpozisyon yok, yumuşak rulo.

**Soru:** Kullanıcı yalnızca stil seçtiğinde zincir (besteci → sesleştirici → ACE VAE), hibrit v2'den daha melodik mi?

**Sonuç (6 Aralık 2026): Hayır, daha kötü.** Melodi: zincir 2,00, hibrit v2 3,25 (p = 0,0003), sıfırdan 2,15. Piyano kontrolü: besteci notaları 2,40, gerçek notalar 4,00. Karar: ince ayar yolu. Ayrıntı: `dinleme/sonuc_zeynep.json`, `docs/makale_deneyler.md` §4.21.

## Zincir

```
stil ──► besteci (RollDiT, 120,1M, bu deneyde eğitilir) ──► nota rulosu (750 × 88, yumuşak)
     ──► sesleştirici (Aşama 1, donmuş) ──► ACE VAE (donmuş) ──► ses
```

## Kod (`kod/`)

| Dosya | Ne yapar | Ortam |
|---|---|---|
| `ortak2.py` | Yollar, dinleme grupları (`random.Random(73)`, tohum 200 + n), log; Aşama 1'in `ortak.py`'sinin üstüne | — |
| `besteci_model.py` | RollDiT: Aşama 1 / v2 gövdesi, 88 kanallı rulo, tek koşul stil | — |
| `zincir.py` | Besteci ve donmuş sesleştirici sarmalayıcıları; rulonun sade tonla seslendirilmesi | ACE |
| `egit.py` | Rulo istatistiği, hız testi, eğitim; kısa deneme kapısı (not sürekliliği + zincir PQ) | ACE |
| `uret.py` | `--asama olcum`: 99 rulo + zincir kesiti. `--asama dinleme`: zincir, hibrit_v2, gercek, piyano kontrolü | ACE |
| `sifirdan_uret.py` | Sıfırdan sistemin dinleme kesitleri | proje |
| `olc.py` | Ses ölçüleri (Aşama 1 ile aynı tanımlar) ve tablo | ACE |
| `melodi_olc.py` | Zincir kesitlerinin melodi ölçüleri | proje |
| `rulo_olc.py` | Besteci rulolarının ölçüleri ve E1_rulo (ezber kontrolü) | proje |
| `dinleme_sayfasi.py` | Ana sayfa (4 kesit, port 8609) ve piyano sayfası (2 kesit, port 8610) | proje |
| `analiz.py` | Ön kayıtlı karar (H1 zincir − hibrit_v2, melodi) ve piyano kontrolü raporu | proje |
| `calistir.ps1` | Hepsini sırayla çalıştırır; yalnızca kullanıcı onayından sonra başlatılır | — |

## Kod testi (4 Aralık 2026, geçici klasörde)

Hız testi, eğitim (20 adım), kapı, üretim (2 parça), sıfırdan kesitleri, üç ölçüm betiği, iki sayfa ve analiz (sahte 20 grupla karar yolu dahil) çalıştı.

- **Hız:** 0,634 sn/adım, 120,1M parametre, GPU 12,5 GB.
- **Kapı:** Öğrenmemiş besteci yalnız ses şartıyla kapıdan geçti. Bu yüzden not sürekliliği şartı eklendi (ön kayıt §3); eklendikten sonra kapıda kaldı (0/10).
- **Gerçek klasörde kalan tek dosya** `rulo_istatistik.json`. Eğitim istatistiği; gerçek çalıştırmada da aynen hesaplanır.

## Çalıştırma (onaydan sonra)

```
Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\iki_asamali_zincir\asama2_besteci\kod\calistir.ps1'
```

Dinleme bitince:

```
python experiments/iki_asamali_zincir/asama2_besteci/kod/analiz.py --listener zeynep
```
