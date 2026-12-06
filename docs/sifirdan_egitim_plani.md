# Sıfırdan eğitim planı: melodiyi az sayıda seviyede toplayan temsil

**Yazıldığı gün:** 16 Kasım 2026. **Durum (17 Kasım 2026):** Bu yol kapandı. Adım 1 ölçümde geçti, kulak kontrolünde geçemedi (`experiments/sifirdan_adim1_kisa_vqvae_denemeleri/README.md`). Adım 1b'de üretici renderer'la da aday tabandan ayrışmadı (A0 − T0 = −0,06, p = 0,76; geçerlilik T4 − T0 = +0,72, p = 0,010; `experiments/sifirdan_adim1b_kisa_renderer_denemeleri/README.md`). Ön kayıtlı kurala göre Adım 2 başlatılmadı. Süre düzeltmesi: tablodaki süreler fazla tahmin edilmişti; loglara göre tam VQ-VAE ~5 saat, renderer ~9 saat, Transformer ~6 saat.

## Yeni yol (17 Kasım 2026): örnekleme ayarı, sonra yeni veriyle yeniden eğitim

"Melodiyi tek seviyede toplama" kapandıktan sonra kullanıcının seçtiği sıra. Bir deneyde tek şey değişir; her adımın kararı kulakla ve önceden yazılmış kuralla verilir.

| Adım | Ne yapılır | Neye dayanıyor | Süre | Senden istenen | Karar |
|---|---|---|---|---|---|
| A ✔ | İnce seviyelerde (1–3) düşük sıcaklık: 1,0 / 0,8 / 0,6 / 0,4; eğitim yok. Ön kayıt: `experiments/ince_seviye_sicaklik_testi_transformer_style10/on_kayit_karar_kurali.md` | Seviye merdiveni: melodi 1–2. seviyeler üretilirken kayboluyor. Ç7 sıcaklığı yalnız bütün seviyelerde ve yalnız yukarı denedi | ~1 saat üretim | ~20 dk dinleme (20 grup × 5) | Anlamlı iyi aday varsa yeni değerlendirme ayarı o olur; yoksa 1,0 kalır |
| B | `transformer_style10` aynı ayarlarla, yalnız veri değişerek yeniden eğitilir: 2.310 → 2.635 train parçası (+325 parça, kullanıcının onayladığı FMA ve Jamendo eklemeleri) | Yarı veri deneyi: "veri önemli" (`experiments/transformer_style10_yari_veri/`). VQ-VAE ve renderer değişmez: gerçek token'larla sistem 3,35–3,60 alıyor, kayıp Transformer'da | ~5 saat | Başlatmadan önce onay | Ön kaydı eğitimden önce yazılır |
| C | Yeni model ile `transformer_style10`, Adım A'da seçilen ayarla tam üretimde kör dinlemeyle karşılaştırılır | — | ~1 saat üretim | ~15 dk dinleme | Yeni − eski anlamlıysa en iyi sıfırdan model yeni model olur; değilse `transformer_style10` kalır. Kazanan arayüze konur |

**Adım A sonucu (17 Kasım):** hiçbir aday anlamlı iyi değil (gerçek 4,20; 1,0 / 0,8 / 0,6 / 0,4 → 1,20 / 1,05 / 1,15 / 1,20); ayar 1,0 kalır. Tam üretim tabana yakın: 80 kesitin 70'i 1 aldı (`experiments/ince_seviye_sicaklik_testi_transformer_style10/README.md`).

**Adım B için dürüst beklenti:** "Veri önemli" kararı yalnız validation kaybına dayanıyordu (yarı veriyle +0,63 nat); ses ölçümleri fark göstermemişti. 4.11'de 0,3–0,4 nat kayıp iyileşmesi kulakta fark yaratmadı. +%14 veri, aynı eğilim sürerse kabaca 0,1 nat kazandırır. Kulakta fark çıkma olasılığı düşük.

Neden VQ-VAE ve renderer yeniden eğitilmiyor: seviye merdiveninde dört seviye de gerçekken melodi puanı 3,35, gerçek sesinki 3,6–4,0. Kayıp, token'lar Transformer'la üretildiğinde oluşuyor (tam üretim ~1,5–1,75). Üç parçayı birden yeniden eğitmek (~19 saat) sonucu hangi parçanın değiştirdiğini ayırt edemez. Yeni veri tokenize edildi: ana VQ-VAE'nin token'ları bütün 2.635 train ve 299 validation parçası için hazır.

## Hedef

Hazır model kullanmadan elde edilebilecek en iyi sistemi kurmak. Hazır bir modeli kendi veriyle ince ayarlamak ayrı ve sonraki bir hat; arayüzde iki sistemin çıktısı da dinlenebilecek.

## Bu plan hangi sonuçlara dayanıyor?

| Sonuç | Kaynak | Çıkan karar |
|---|---|---|
| Melodiyi 0, 1 ve 2. seviyeler birlikte taşıyor: 1. seviye gerçek olunca +0,95, 2. seviye gerçek olunca +0,50 puan | `experiments/seviye_merdiveni_testi_transformer_style10/dinleme/sonuc.json` | Temsil değişmeli: melodi daha az seviyede toplanmalı |
| 3. seviyenin üretilmiş ya da gerçek olması melodiyi değiştirmiyor (−0,25, p = 0,16) | aynı dosya | 3. seviye token olarak üretilmez |
| İnce seviyeleri daha iyi tahmin eden model kulakta fark yaratmadı (−0,05, p = 0,83); 1–2. seviyelerde kayıp 5,0–5,4 nat, doğruluk %7 | `experiments/asama2_nedensel_ince_seviye_modeli/` | Aynı temsil üzerinde yeni bir Transformer eğitmek çözüm değil |
| 0. seviyenin üretilmesi ayrıca ~1 puan kaybettiriyor (2,75 → 1,75) | `experiments/kaba_seviye_testi_transformer_style10/` | Bu plan o kaybı doğrudan hedeflemiyor; son adımda ölçülür |
| VQ-VAE eğitiminde seviye bırakma yok; kayıp yalnızca mel L1 + MSE | `configs/vqvae.yaml`, `src/train/train_vqvae.py` (`reconstruction_loss`) | Literatürdeki iki teknik eksik (aşağıda D1, D2) |

## Değişiklikler

Her biri ayrı denenir; bir deneyde tek şey değişir.

| Kod | Değişiklik | Literatürdeki karşılığı | Çözdüğü | Çözmediği / riski |
|---|---|---|---|---|
| D1 | **Seviye bırakma:** VQ-VAE eğitilirken her örnekte rastgele yalnızca ilk k seviye kullanılır | SoundStream, EnCodec (quantizer dropout) | Erken seviyeler en önemli bilgiyi taşımaya zorlanır; çözücü az seviyeyle de çalışır | Melodinin özellikle 0. seviyeye gideceğini garanti etmez |
| D2 | **0. seviyeye kroma hedefi:** 0. seviyenin tek başına çıktısından kroma (hangi notaların çaldığı) tahmin ettiren ek kayıp | SpeechTokenizer, Mimi: ilk seviyeye anlamsal bilgi damıtma. Orada hazır model kullanılıyor; burada hedef sinyalden hesaplanıyor, yani sıfırdan kalıyor | Melodiyi 0. seviyede toplar | Yeniden kurma kalitesi düşebilir; ritim ve tınıyı hedeflemez |
| D3 | Renderer seviye bırakmayla yeniden eğitilir | Güncel sistemlerde ince ayrıntıyı çözücü üretir | Verilmeyen seviyelerin ayrıntısını renderer üretir | Eğitimi uzun (~33 saat) |
| D4 | Transformer yalnızca melodiyi taşıyan seviyeleri üretir | AudioLM / MusicLM iş bölümü | Tahmin edilmesi gereken token sayısı azalır | Veri azlığını (176 saat) çözmez |

## Adımlar ve geçiş koşulları

Bir adımın koşulu sağlanmadan sonraki adıma geçilmez. Eşiklerin sayıları Adım 0'dan sonra, Adım 1 başlamadan önce bir ön kayıt dosyasına yazılır ve özeti log'a girer.

| Adım | Ne yapılır | Süre | Senden istenen | Geçiş koşulu |
|---|---|---|---|---|
| 0 | Taban ölçümü, eğitim yok: mevcut VQ-VAE'de yalnız 0, 0–1, 0–2, 0–3. seviyelerle yeniden kurmada L1 ve melodi ölçümü | ~15 dk | — | Yok (taban sayıları verir) |
| 1 | Kısa VQ-VAE denemeleri (8.000 adım): D1; D1 + D2. Karşılaştırma: mevcut kısa deneme (`vqvae_rvq4_x4_short`: L1 3,79 dB, melodi 0,71) | ~1,3 saat × 2 | — | Az seviyeyle melodi ölçümü tabandan belirgin yüksek; tüm seviyelerle kalite belirgin düşmemiş |
| 2 | Seçilen ayarla tam VQ-VAE (150.000 adım) | ~27 saat | — | Adım 1'deki fark tam eğitimde de duruyor |
| 3 | Renderer (D3), sonra gerçek token'larla seviye merdiveni dinlemesi (Transformer yok) | ~33 saat | ~20 dk dinleme | Az seviyeli hâl, tüm seviyeli hâle yakın melodi puanı alıyor. Kaç seviyenin üretileceği burada belirlenir |
| 4 | Transformer (D4); ara kontrol eğitim kodunun içinde, eşik sağlanmazsa kendisi durur | ~5–7 saat | ~20 dk dinleme | Tam üretimde melodi puanı mevcut sistemden (1,75) anlamlı yüksek |

Toplam: yaklaşık 70 saat hesaplama, iki kısa dinleme.

## Önceki hatalara karşı kurallar

| Önceki hata | Bu plandaki kural |
|---|---|
| Temsilin melodiyi nerede taşıdığı üç eğitimden sonra öğrenildi | Transformer'dan önce temsil gerçek token'larla sınanır (Adım 3) |
| Validation kaybı düştü, kulakta fark çıkmadı | Kayıp geçiş koşulu değildir; Adım 3 ve 4'ün koşulu kör dinlemedir |
| Uzun eğitimler ucuz testlerden önce yapıldı | Her uzun eğitimden önce kısa deneme ve önceden yazılmış eşik (Adım 1) |
| Ara kontrol zamanında yapılmadı | Ara kontrol kodun içinde; eşik sağlanmazsa eğitim durur |
| Veri ve tasarım aynı anda değişti | Bütün adımlar aynı train setinde (2.635 parça); her deneyde tek değişiklik |

Validation ve test setleri değişmez. Test seti kullanılmaz.

## Bilinen sınırlar

- D1 ve D2'nin bu veriyle işe yarayacağı kanıtlı değil; Adım 1 bunun için var.
- 0. seviyeyi üretmenin maliyeti (~1 puan) veri ve model boyutuyla ilgili olabilir. Melodi 0. seviyede toplanırsa o seviyeyi tahmin etmek zorlaşabilir. Bunu yalnızca Adım 4 gösterir.
- Güncel sistemler 7.000–20.000 saat veriyle eğitiliyor; bu sistem 176 saatle. Sıfırdan hattın tavanı bununla sınırlı; makalede açıkça yazılacak.
