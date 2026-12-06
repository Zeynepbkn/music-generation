# Literatür Taraması ve Uygulama Kontrol Listesi

Bu dosya 1 Kasım 2026 tarihli ilk planın kaydıdır; aşağıdaki uygulama durumları güncel değildir.
Melodik üretim için güncel değerlendirme: [19 Kasım 2026 literatür ve karar notu](melodik_uretim_literatur_2026-11-19.md).

Atıf sayıları Semantic Scholar'dan 2026-11-01'de alındı ve zamanla değişir. Yüksek atıf, yöntemin bu veri setinde en iyi sonucu vereceğini göstermez; yeni çalışmalar da doğal olarak daha az atıflıdır. Her yöntem validation sonucuyla doğrulanacak.

## Benimsenen yöntemler

| Faz | Yöntem | Kaynak (yıl, atıf) | Projede kullanımı | Durum |
|---|---|---|---|---|
| Vocoder | Griffin-Lim | Temel yöntem | İki sistemin ortak vocoder'ı | Yapıldı |
| Vocoder | Vocos | Siuzdak, 2023, 320 | Sıfırdan eğitilmiş vocoder; kullanıcı kararıyla şimdilik eklenmedi | Ertelendi |
| Vocoder | Çoklu çözünürlüklü mel ve ayırıcılar | BigVGAN, 2022, 541 | Vocoder eklenirse kullanılır | Ertelendi |
| VQ-VAE | Finite Scalar Quantization | Mentzer vd., 2023, 663 | EMA VQ ile karşılaştırıldı; RVQ ×4 seçildi | Yapıldı |
| VQ-VAE | RVQ iyileştirmeleri, çoklu ölçekli kayıp | Improved RVQGAN, 2023, 944 | 4 seviyeli RVQ kullanıldı; çoklu ölçekli kayıp eklenmedi | Kısmen yapıldı |
| Diffusion | Flow Matching | Lipman vd., 2022, 7.439 | Renderer'ın eğitim yöntemi | Uygulandı |
| Diffusion | Rectified Flow | Liu vd., 2022, 4.575 | Doğrusal yol ve az adımlı örnekleme; reflow kullanılmadı | Kısmen uygulandı |
| Diffusion | EDM | Karras vd., 2022, 4.167 | EMA ve Heun örnekleyici; ön koşullama kullanılmadı | Kısmen uygulandı |
| Diffusion | Min-SNR ağırlıklandırma | Hang vd., 2023, 352 | Yalnızca DDPM tabanı için | Planlandı |
| Diffusion | Sıfır terminal SNR | Lin vd., 2023, 397 | Yalnızca DDPM tabanı için | Planlandı |
| Diffusion | DPM-Solver | Lu vd., 2022, 2.732 | Yalnızca DDPM tabanı için örnekleyici | Planlandı |
| Koşullama | Classifier-Free Guidance | Ho ve Salimans, 2022, 7.672 | Tür, enstrüman ve mood etiketleri düşürülerek | Planlandı |
| Transformer | Delay pattern ve guidance | MusicGen, 2023, 870 | RVQ seçilirse delay pattern, guidance her durumda | Planlandı |
| Uzun form | Zaman koşullaması | Stable Audio, 2024, 273 | Parçadaki konum ve toplam süre koşulu | Planlandı |
| Veri artırma | Beat uyumlu mixup | MusicLDM, 2023, 174 | Küçük sınıflar için deneme | Deneysel |

## Benimsenmeyenler

- Önceden eğitilmiş BigVGAN ve EnCodec: "sıfırdan" kuralıyla çelişir.
- Rotation Trick (2024, 70 atıf): Atıf azdır, ancak FSQ denemesi başarısız olursa kullanılır.
- ACE-Step ve benzeri büyük modeller: Bu ölçekteki veri ve bütçe için fazla büyük; yalnızca flow matching tercihini destekleyen kanıt olarak kullanıldı.
