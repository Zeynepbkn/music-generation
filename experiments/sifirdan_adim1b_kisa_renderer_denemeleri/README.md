# Adım 1b: yalnız 0. seviyeyi gören kısa renderer denemeleri

**Tarih:** 16–17 Kasım 2026. **Durum:** Bitti. **Karar (ön kayıtlı kurala göre):** tek seviyede melodi toplama fikri bu tasarımla kapandı; tam VQ-VAE eğitimi (Adım 2) başlatılmadı.

Plan: `docs/sifirdan_egitim_plani.md`. Önceki adım: `../sifirdan_adim1_kisa_vqvae_denemeleri/README.md`.

## Soru

Adım 1'de "seviye bırakma + kroma" VQ-VAE'si ölçümde (kroma korelasyonu, yalnız 0. seviye 0,714 / taban 0,483) iyi göründü, kulakta görünmedi (1,22 / 1,11, p = 1,0). İki açıklama vardı:

1. Melodi bilgisi 0. seviyede yok.
2. Bilgi var, ama L1 ile eğitilmiş VQ-VAE çözücüsü onu duyulur hâle getiremiyor.

Bu deneme ikinciyi sınadı: çözücü yerine, yalnız 0. seviyeyi görerek eğitilmiş üretici bir renderer (flow matching) kullanıldı.

## Ön kayıt

`on_kayit_karar_kurali.md`, sha256 `c38b7be0c61c68fad68d18894adf93d63b1595d77cdd62bccd647221166226a3`. Bu özet üç eğitimin `train.log` dosyasında ve `kulak_kontrolu/uretim.log` dosyasının ilk satırında aynı; dosya eğitimlerden sonra değişmedi.

## Eğitimler (10.000 adım, aynı seed, diğer ayarlar `renderer_flow_main` ile aynı)

| Hâl | Deney | VQ-VAE | Verilen seviyeler | Val loss | Val L1 |
|---|---|---|---|---|---|
| T4 | `renderer_kisa_taban_4seviye` | `vqvae_kisa_taban_veri2635` | 0–3 | 0,264 | 5,03 dB |
| T0 | `renderer_kisa_taban_0seviye` | `vqvae_kisa_taban_veri2635` | 0 | 0,289 | 6,46 dB |
| A0 | `renderer_kisa_aday_0seviye` | `vqvae_kisa_seviye_birakma_kroma` | 0 | 0,291 | 6,85 dB |

Her eğitim ~56 dk (3 it/s). Token çıkarma çıktıları: `token_cikarma_*.txt`. Zincir: `calistir.ps1`.

## Kulak kontrolü

Betik: `src/eval/renderer_level_listening.py`. Önceki dört dinleme testinin parçaları ve 4 eğitim örneği hariç tutuldu (113 parça). Her parçanın ortasından 20 sn; renderer çıktıları seed 0, hepsi Vocos, ses düzeyi eşitlenmiş. Harfler rastgele, 1–5 melodi puanı, tek dinleyici.

**Ön kayıttan sapma:** 20 parça (stil başına 2) yazılmıştı, 18 çıktı. Dışarıda bırakılan parçalardan sonra bir stilde yeni validation parçası kalmadı; diğer dokuz stilde 2'şer parça var. Karar kuralı değişmedi.

### Sonuç (18 grup, 72 puanın hepsi verildi)

| gercek | T4 | T0 | A0 |
|---|---|---|---|
| 4,00 | 2,83 | 2,11 | 2,06 |

| Karşılaştırma | Fark | Yüksek / eşit / düşük | p | Anlamlı |
|---|---|---|---|---|
| T4 − T0 (geçerlilik) | +0,72 | 11 / 5 / 2 | 0,010 | evet |
| **A0 − T0 (karar)** | **−0,06** | 3 / 10 / 5 | 0,76 | **hayır** |
| A0 − T4 (rapor, karara girmez) | −0,78 | 1 / 7 / 10 | 0,008 | evet |

Dosyalar: `kulak_kontrolu/dinleme/puanlar.csv`, `cevap_anahtari.json`, `sonuc.json`, `kulak_kontrolu/uretim.log`, `kulak_kontrolu/kesitler/`.

## Yorum

- **Kurulum geçerli.** Kısa eğitime rağmen renderer, bütün seviyeler verildiğinde yalnız 0. seviyeye göre belirgin daha iyi melodi verdi (+0,72). Yani test bilgi farkını duyabiliyor; "kısa eğitim testi köreltti" açıklaması burada geçerli değil.
- **Aday, tabandan ayrışmadı.** Üretici renderer'la da A0 = T0. Adım 1'de çözücüyle de aynı çıkmıştı (1,22 / 1,11). İki farklı ses kurucuyla aynı sonuç: kroma hedefi 0. seviyeye duyulur melodi bilgisi koymadı. Açıklama 2 (çözücü bulanıklığı) desteklenmedi; açıklama 1 daha olası.
- **Ölçüm yine yanılttı.** Kroma korelasyonu, modele doğrudan kroma hedefi verildiğinde melodiyi ölçmüyor; modelin öğrendiği şey ortalama nota sınıfı dağılımı, duyulan ezgi değil.
- **Sınır:** A0'daki etki seviye bırakma ile kroma hedefinin toplamı; ikisi ayrılmadı. Tek dinleyici.

## Sonraki adım

Ön kayıtlı kurala göre Adım 2 başlatılmadı. Bu yol (melodiyi tek seviyede toplamak) kapandı. Kalan seçenekler `docs/sifirdan_egitim_plani.md` içinde.
