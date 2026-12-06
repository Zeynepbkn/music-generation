# Hibrit pilot: ACE-Step VAE gizili + sıfırdan flow matching üretici

**Durum (24 Kasım 2026, 16:13):** İlk kontrol geçti, kapı düzeltildi. Gizil çıkarma ve eğitim zinciri çalışıyor.

**Neden hibrit?** Sıkıştırıcı hazır, dondurulmuş bir bileşen: ACE-Step 1.5 VAE, 48 kHz, saniyede 25 kare × 64 kanal. Üretici ise sıfırdan eğitiliyor. Bu yüzden 1. yolun "hiç hazır bileşen yok" tanımına uymuyor ve ayrı raporlanacak.

## Plan

| Adım | Ne | GPU | Dinleme |
|---|---|---|---|
| 1 | Hız testi: VAE kodlama hızı, DiT adım süresi → `max_steps` | ~10 dk | — |
| 2 | İlk kontrol: VAE yeniden kurma PQ'su ≥ gerçek − 0,3 | ~5 dk | — |
| 3 | Bütün train ve validation verisini gizile çevirme | hız testine göre (tahmin 3–5 sa) | — |
| 4 | DiT eğitimi; 2. saatte kısa deneme kapısı, sonra erken durdurma | ≤ 10 sa | — |
| 5 | Ezberleme kontrolü (E1) | ~30 dk | — |
| 6 | Kör dinleme: gerçek, sıfırdan, hibrit, ace_sifir | ~30 dk üretim | 20 grup, ~15 dk |

## İlk kontrol (§3): GEÇTİ (24 Kasım 2026)

- **Ön kayıt:** İlk özet `efdfabbb…`. Değişiklik notu eklendi: §3'te parça seçimi, new age'de yeterli kullanılmamış parça kalmadığı için değişti. Yeni özet `e1138c40…`; ikisi de `uretim.log`'da.
- **Gizilin çıkarılışı:** ACE-Step'in eğitim yolu (`acestep/training_v2/preprocess_vae.py`):
  - `vae.encode(x).latent_dist.sample()`, ölçekleme yok.
  - Girdi 48 kHz stereo, [−1, 1].
  - Çıktı saniyede 25,0 kare × 64 kanal.
  - Gizil ortalaması −0,04, standart sapması 0,96 (kanal başına 0,62–1,06).
- **Sonuç** (40 kesit × 20 sn, `ilk_kontrol/sonuc.json`):

| | PQ | 
|---|---|
| Gerçek | 7,72 |
| VAE ile yeniden kurma | 7,78 |
| Fark (koşul ≥ −0,3) | **+0,06** |

- **Mel L1:** 2,82 dB. VQ-VAE'nin 3,79 dB'si ile doğrudan karşılaştırılamaz: mel ayarları ve örnekleme hızı farklı.
- **Stil başına PQ farkı** (raporlanan, karar dışı): −0,26 (new age) ile +0,27 (other) arasında.
- **Hız:** Kodlama gerçek zamanın 42 katı, çözme 46 katı (float32). Bütün train verisi (202,6 sa) yaklaşık 4,8 saatte, validation yaklaşık 0,5 saatte gizile çevrilir.
- **Dinleme:** İstenirse `ilk_kontrol/gercek/` ve `ilk_kontrol/yeniden/` aynı adlı dosyalarla kulakla karşılaştırılabilir. Karara girmez.

## Hız testi (24 Kasım 2026, `hiz_testi.json`)

- **Model:** 40,9 M parametre (12 × 512, adaLN-single).
- **Adım süresi:** 0,210 sn/adım (batch 16, bf16, RTX 5060 Ti), GPU belleği 4,8 GB.
- **`max_steps`** = min(100.000, ⌊10 sa / 0,210 sn⌋) = **100.000** (yaklaşık 5,8 sa eğitim + validation).

## Kısa deneme kapısı düzeltildi (24 Kasım 2026, eğitimden önce)

- **Sorun:** Eğitilmemiş model ile kapı kodu denendi. VAE gürültü gizilini çözünce PQ **5,88** çıktı ve 10 kesitin hiçbiri sessiz değildi. Yalnızca PQ ≥ 5,0 koşulu çökmüş bir eğitimi yakalamazdı.
- **Düzeltme (kullanıcı onayıyla, ön kayıt §4):** Kapı her çalıştığında aynı seed'lerle bir gürültü tabanı ölçülüyor. Saf gürültü gizili gerçek kanal istatistikleriyle ölçeklenip çözülüyor. Yeni koşul PQ(model) ≥ max(5,0, PQ(gürültü tabanı) + 0,5). Gürültü kesitleri `kisa_kapi/gurultu_tabani/` klasörüne yazılıyor.
- **Ön kayıt özeti:** `e1138c40…` → `fcdacc5e…`, ikisi de `uretim.log`'da.
- **Deneme:** Eğitilmemiş model ile kapı KALDI (PQ 5,88, gereken 6,38).

## Zincir başladı (24 Kasım 2026, 16:13)

`kod/calistir.ps1` ilk önce gizilleri çıkarıyor (~5,3 sa), sonra DiT'i eğitiyor (≤ ~6 sa). Kısa deneme kapısı eğitimin 2. saatinde. İlerleme `uretim.log`'da, konsol çıktısı `konsol/` klasöründe.

## Eğitimden sonrası (§5–6): kod yazıldı ve denendi (24 Kasım 2026)

| Betik | Ortam | Ne |
|---|---|---|
| `kod/uret.py --asama kontrol` | ACE | §5: 40 kesit, sıralama istemlerinin stilleri, seed 2000 + sıra → `kesitler/kontrol/hibrit/` |
| `kod/olc.py` | ACE | §5: E1, PQ ve KAD; train ve validation CLAP gömmeleri v3'ten okunur → `olcumler/kontrol.json` |
| `kod/uret.py --asama dinleme` | ACE | §6: hibrit ve ace_sifir, grup n için seed n → `kesitler/dinleme/` (yalnızca E1 geçerse) |
| `kod/sifirdan_uret.py` | proje | §6: `transformer_style10_ton_kaydirma`, CFG 3, T 1,0, top-k 250, renderer + Vocos, seed n |
| `kod/dinleme_sayfasi.py` | proje | §6: 20 grup × 4 kesit, `random.Random(47)`, 3 soru → `dinleme/sayfa/` |
| `kod/analiz.py --listener zeynep` | proje | §6: H1 (kalite), H2 (melodi), Holm, karar tablosu |

- **Dinleme grupları** (`ortak.listening_groups`): Stil başına 2 validation parçası, `random.Random(43)`. Pilot ve sıralama istemlerinin parçaları dışarıda.
- **Kod denemesi:** Eğitilmemiş modelle, geçici klasörde yapıldı.
  - E1 eşiği 0,9992, σ 0,2573, ace_sifir PQ 8,115. Üçü de v3'teki değerlerle aynı.
  - 3 × 20 dinleme kesiti üretildi, sayfa kuruldu. Analiz sahte puanlarla çalıştı.
  - Denemeler `HIBRIT_LOG` ile ayrı bir loga yazdı, `uretim.log`'a dokunmadı.
- **Karar tablosundaki boşluk:** Tablo "ikisi de anlamsız, ama bir ortalama < 0" durumunu kapsamıyor. `analiz.py` bu durumu "Fark gösterilemedi (tablo dışı)" diye etiketliyor. Sonucu tablodaki "Fark gösterilemedi" satırıyla aynı: sıfırdan sistem olduğu gibi kalır.
- **`kod/calistir_sonra.ps1`:** 24 Kasım 2026'da başlatıldı. Eğitimin bitmesini bekliyor, sonra §5'i ve (E1 geçerse) §6'nın kesitlerini ve sayfasını hazırlıyor. Kısa deneme kapısı kalırsa ya da bir adım hata verirse hiçbir şey yapmıyor.

## Disk doldu, zincir yeniden başlatıldı (24 Kasım 2026)

- **18:30:** Gizil çıkarma train 821/3001'de durdu: C: diski doldu (`OSError: 0 written`). Bekleyici de kapandı.
- **22:11:** Kullanıcı onayıyla pip önbelleği temizlendi (10,7 GB; diskte 11 GB boş yer oldu). İki zincir yeniden başlatıldı.
- **Yeniden başlatma:** Bitmiş gizil dosyaları korundu, 2.181 parça kaldı. Bekleyici artık yalnızca kendi başlangıcından sonraki log satırlarına bakıyor.

## Eğitim, kapı ve güvenlik kontrolü (25 Kasım 2026)

- **Eğitim:** 01:43'te başladı, 04:44'te erken durdurmayla bitti (50.000 adım, 2,96 sa).
  - Validation kaybı düzenli indi: 2,04 → 1,145 (34.000. adım = `best.pt`).
  - **35.800. adım civarında eğitim çöktü.** Eğitim ve validation kaybı ~2,0'ye fırladı, yani başlangıç düzeyine (eğitilmemiş model 2,04). Bir daha toparlanmadı; sabır 8 ölçümde doldu.
  - `best.pt` çöküşten önce kaydedildi. Kapı, E1 ve bütün dinleme kesitleri ondan üretildi, yani çöküş bu sonuçları etkilemiyor. `last.pt` çökmüş modeldir, kullanılmaz.
  - **Muhtemel neden:** bf16'da lr 3e-4 ile kararsızlık (dikkat logitlerinde patlama). Uzun eğitim için ayrı ön kayıtta önerilecekler: qk-norm, daha düşük lr, EMA.
- **Kısa deneme kapısı (§4):** GEÇTİ (34.000. adım).
  - PQ 7,03; gürültü tabanı 5,43, gereken ≥ 5,93.
  - Sessiz ya da NaN kesit yok: 0/10.
- **Güvenlik kontrolü (§5):** GEÇTİ. E1 0/40 (eşik 0,9992).
  - Raporlanan, karar dışı:

    | | PQ | KAD |
    |---|---|---|
    | hibrit (yalnızca stil etiketi) | 7,14 | 28,6 |
    | ace_sifir (aynı 40 istem, tam açıklama) | 8,12 | 97,5 |

  - Keşif amaçlı karşılaştırma (aynı referans, farklı 40 kesit, ön kayıtta yok): sıfırdan model KAD 162,9, gerçek müzik 8,7.
- **Dinleme sayfası:** 04:53'te hazırlandı (20 grup × 4 kesit). Port 8606.

## Dinleme sonucu ve karar (1 Aralık 2026)

`dinleme/sonuc_zeynep.json`: 20/20 grup.

| Kaynak | Melodi | Kalite | Stil |
|---|---|---|---|
| Gerçek | 4,85 | 4,85 | 4,75 |
| ACE-Step ince ayarsız | 3,45 | 3,70 | 3,80 |
| Sıfırdan | 1,90 | 1,55 | 1,85 |
| Hibrit | 1,60 | 1,80 | 1,70 |

- **H1, kalite (hibrit − sıfırdan):** +0,25; 6 yüksek / 10 eşit / 4 düşük; p_holm 0,61.
- **H2, melodi (hibrit − sıfırdan):** −0,30; 6 yüksek / 4 eşit / 10 düşük; p_holm 0,61.
- **Karar (ön kayıtlı kural):** Fark gösterilemedi; sıfırdan sistem olduğu gibi kalır.
- **Yorum:** KAD'daki büyük iyileşme kulağa yansımadı. Darboğaz VAE değil, DiT'in (41M parametre, 3 saat, yalnızca stil etiketi, 202 saat veri) müzikal yapı öğrenememesi.
- **Sonraki adımlar için literatür notu:** `docs/ses_sentezi_literatur_2026-12-01.md`.
