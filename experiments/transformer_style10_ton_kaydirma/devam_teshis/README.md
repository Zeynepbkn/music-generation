# Üretim sorunu: bulgular ve devam testi

19 Kasım 2026. Bu çalışma yeni eğitim veya örnekleme taraması değildir.

## Eldeki dinleme sonucu

`../melodi_teshis/puanlar.csv` ve cevap anahtarı, dört stil için:

| Yol | Ortalama melodi puanı |
|---|---:|
| Gerçek mel → Vocos | 4,50 |
| Gerçek token → renderer → Vocos | 4,50 |
| Transformer'ın sıfırdan ürettiği token → aynı renderer → Vocos | 1,25 |

Bu küçük set, zincirin gerçek token'larla melodiyi koruyabildiğini gösterir. Bağımsız üretimin sorunu yalnızca
Griffin–Lim değildir; Vocos kullanıldığında da sürmektedir. Dört örnek genelleme için yeterli değildir. Renderer'ın
üretilen token dağılımındaki dayanıklılığı bu testle gerçek token'lardaki başarısından ayrı ölçülmüş değildir.

## Tekrar edilmeyecek deneyler

- Genel CFG/top-k taraması: `../../ornekleme_dinleme_transformer_style10/README.md`; kulakta anlamlı iyileşme yok.
- İnce seviyelerde düşük sıcaklık: `../../ince_seviye_sicaklik_testi_transformer_style10/README.md`; başarılı aday yok.
- Gerçek kaba seviye ile ince seviyeleri yeniden üretme ve ayrı ince-seviye modeli: eski deneylerde açığı kapatmadı.
  `../../asama2_nedensel_ince_seviye_modeli/README.md`: eski 2,45, yeni 2,40; p=0,83.
- Melodiyi tek seviyede toplama: `../../sifirdan_adim1b_kisa_renderer_denemeleri/README.md`; kulakta doğrulanmadı.

Yeni test, bu seviyeleri zorlayarak üretme deneylerinden farklıdır: ilk ~5 saniyedeki BÜTÜN seviyeler verilir;
sonrasında hiçbir gerçek token verilmez.

## Kod kontrolü

`python src/eval/check_token_generation.py`: gecikmeli token sıralaması ve geri dönüşü, pencere kesimleri,
nedensellik, toplu/artan bağlamla hesaplama tutarlılığı, başlangıcın korunması ve eski kaba seviye zorlama davranışı.
Sayısal sonuçlar `kod_kontrolu.json` dosyasındadır. Asıl 100.000-adım checkpoint'i üzerinde aynı bağlamla toplu ve
artan hesap arasındaki en büyük logit farkı ayrıca `uretim_bilgisi.json` içine yazılır. Bu kontroller seçilen
yollarda hata bulmadı; bütün uygulamanın hatasız olduğunun kanıtı değildir.

`src/models/transformer.py:generate` fonksiyonuna isteğe bağlı `prefix` eklendi. Varsayılan üretim, eğitim kodu,
checkpoint'ler ve Optuna süreci değiştirilmedi. Başlangıç yalnız geçmişteki token'ları verir; geleceğe erişim yoktur.

## Dinleme

`python src/eval/prepare_continuation_listening.py`

- Model: `../checkpoints/best.pt`, 100.000 adım, validation loss 4,7916.
- Ayarlar sabit: CFG 3, sıcaklık 1, top-k 250, seed 0. Ayar taraması yok.
- Dört stil: jazz, ambient, electronic, classical. Referanslar yalnız validation'dan, önceki küçük testteki parçalar.
- Her grupta üç kör kesit: gerçek token'lardan yeniden oluşturma, bağımsız üretim, gerçek başlangıçtan devam üretimi.
- Başlangıç 108 token karesi (~5,02 sn), puanlanan devam 215 kare (~9,98 sn).
- Devam örneklerinin KOPYALANAN BAŞLANGICI PUANLAMADAN ÇIKARILIR. Bütün puanlanan sesler ~10 saniyedir.
- Devam ve gerçek referans aynı tam uzunlukta renderer + Vocos'tan geçirilir ve aynı yerden kesilir.
- Sesler -20 LUFS hedefine eşitlenir, gerekiyorsa tepe sınırlaması uygulanır.
- Başlangıç + devamın tamamı, geçişi dinlemek için sayfanın altında açık etiketle ayrıca sunulur.
- Gerçek referans ile bağımsız üretim farklı bestelerdir. Devamın gerçek parçanın devamıyla aynı olması beklenmez.

Bu set keşif amaçlıdır; ton kaydırmanın ön kayıtlı 40 grupluk taban–aday testi değildir. Kör puanlama bitmeden
`cevap_anahtari.json` açılmamalıdır. Puanlar `puanlar.csv` içine kaydedilir.

## Sonuç nasıl kullanılacak?

Devam üretimi de düşük puan alırsa, gerçek bir başlangıç sağlamak mevcut modelin sorununu çözmemiş olur.
Başlangıçtan sonra belirgin iyileşme varsa, bu yalnızca koşullu devam için bir olumlu bulgudur; sıfırdan besteleme
başarısı diye raporlanmaz. Az örnek ve tek dinleyiciyle kesin neden veya anlamlı başarı ilan edilmez.

Optuna'nın düşük validation kaybı tek başına uzun eğitim gerekçesi sayılmayacak. Mevcut tarama tamamlanan
denemelerin checkpoint'lerini sildiğinden, bitmiş adayların sesleri doğrudan üretilemez; seçilen ayarın yeniden
eğitilmesi gerekir. Sırf loss sıralamasına dayanarak iki yeni uzun eğitimin otomatik başlatılması önerilmiyor.
