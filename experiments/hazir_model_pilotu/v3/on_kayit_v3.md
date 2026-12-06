# Ön kayıt: LoRA v3, tam train verisiyle ince ayar

**Tarih:** 23 Kasım 2026. Bu metin eğitim başlamadan yazıldı. sha256'sı `v3/uretim_v3.log` dosyasının ilk satırında.

**Neden:** LoRA v2'nin son dinlemesinin kararı "Fark gösterilemedi" oldu (`v2/dinleme/sonuc_zeynep.json`). Ön kayda göre sıradaki adım, aynı ayarlarla tam veride tek bir deneme. En iyi v2 adayı (ep100, 0,5 güç) stilde ince ayarsız modelden +0,45 öndeydi, ama Holm p = 0,28 idi.

**Soru:** 200 parça yerine bütün train verisiyle (3.001 parça) eğitilen LoRA, yarım güçte, ince ayarsız ACE-Step'ten stilde daha iyi mi?

## 1. Eğitim

- **Veri:** Bütün train parçaları (3.001 parça, `exclude_reason` boş olanlar).
  - Her parçanın ortadaki 60 saniyesi kullanılır, toplam 50 saat.
  - Stil oranları train'deki gibidir, dengelenmez (jazz 743 … lofi 139).
  - Validation ve test hiç kullanılmaz. Test mühürlü kalır.
- **Hazırlık:** Disk yeri az olduğu için veri 250 parçalık parçalar hâlinde hazırlanır. Her parçanın FLAC dosyaları Side-Step ile tensöre çevrildikten sonra silinir. Altyazılar v1/v2 ile aynı kuralla yazılır (`ortak.caption`).
- **Ayarlar:** v2 ile aynı.
  - rank 64, alpha 64, dropout 0,1, lr 1e-4, cosine,
  - batch 1 × birikim 4, warmup 100 adım,
  - shift 3, CFG bırakma 0,15, seed 42.
- **Değişen tek şey epoch sayısı.** Bir tam veri epoch'u v2'nin 15 epoch'una denk gelir. v2'de validation kaybı 50. epoch'tan sonra neredeyse düzleşmişti. Bu yüzden:
  - en fazla 20 epoch,
  - her epoch sonunda checkpoint ve validation kaybı.
- **Erken durdurma:** v2 ile aynı.
  - Validation kaybı aynı 30 validation parçasında (`v2/val_tensor`), 4 sabit çekilişle (seed 1234), CFG kapalı ölçülür.
  - 3 ardışık ölçümde iyileşme olmazsa eğitim durur.
  - b = kaybın en düşük olduğu epoch. b = 0 çıkarsa b = 1 alınır.
- **Disk:** Yalnızca en iyi checkpoint saklanır. Diğerleri bir sonraki ölçümden sonra silinir. Kayıp eğrisinin tamamı `v3/lora/val_kaybi.csv` dosyasına yazılır.

## 2. Aday ve otomatik güvenlik kontrolü (dinleme yok)

- **Tek aday:** v3 = b checkpoint'i, 0,5 güç. Ölçek seçimi yapılmaz; v2'de en iyi sonucu 0,5 vermişti.
- **Kesitler:** v2'nin 40 sıralama istemi (`v2/siralama_istemleri.json`), seed 2000 + istem sırası. ace_sifir ve v2 (ep100_g050) kesitleri aynı istem ve aynı seed'lerle zaten var (`v2/adaylar/`).
- **Ölçüler:** v2 ile aynı tanımlar.
  - PQ: Audiobox Aesthetics production quality.
  - KAD: CLAP gömmeleriyle verimize uzaklık; yalnızca raporlanır.
  - E1 (ezberleme): eğitim pencereleri bu kez 3.001 parçanın ortadaki 60 saniyesinden çıkarılır. Eşik yeniden hesaplanır (validation parçalarında aynı değerin 99. yüzdeliği).
- **Güvenlik koşulu:**
  - E1 geçmeli (eşiği aşan kesit oranı ≤ %20).
  - PQ(v3) ≥ PQ(ace_sifir) − 0,25 olmalı.
  - Koşul sağlanmazsa dinleme yapılmaz, karar "**v3 bozulma**" olur.

## 3. Son kör dinleme (karar burada)

- **Gruplar:** 20 grup. Sıralama istemlerinin her stildeki ilk ikisi (`s_<stil>_01`, `s_<stil>_02`). Bu istemler daha önce hiç dinlenmedi.
- **Kesitler:** Her grupta 4 kesit:
  - gerçek (parçanın ortadaki 20 saniyesi),
  - ace_sifir,
  - v2 (ep100_g050),
  - v3.
- **Sunum:** Gruplar, sıralar ve harfler `random.Random(17)` ile karıştırılır. 44,1 kHz mono, −20 LUFS.
- **Sorular:** Kalite ve stil, 1–5 puan.
- **Ana testler:** Grup bazında iki yönlü Wilcoxon, Holm düzeltmesi (2 test), α = 0,05.
  - B1 = v3 − ace_sifir, stil puanı.
  - B2 = v3 − v2, stil puanı.
- **Koruma (K):** v3'ün kalite ortalaması − ace_sifir ≥ −0,5.
- **Raporlanan (karar dışı):**
  - v2 − ace_sifir; v2 sonucunun yeni istemlerde tekrarı.
  - Her koşulun gerçek müzikten farkı.
- **16'dan az tam grup varsa analiz yapılmaz.**

| Durum | Karar |
|---|---|
| B1 anlamlı ve pozitif, K geçiyor | **Tam veri uyarlıyor.** Arayüzde varsayılan model v3 olur |
| B1 anlamlı değil, K geçiyor, v3'ün stil ortalaması ≥ v2 | **Fark gösterilemedi.** Arayüzde varsayılan v3 olur (en az v2 kadar iyi ve daha çok veri görmüş), ama üstünlük iddia edilmez |
| Diğer bütün durumlar | **Tam veri kazanç getirmedi.** Arayüzde varsayılan v2 kalır |

B2 anlamlı ve pozitifse ayrıca "tam veri 200 parçadan iyi" sonucu yazılır.

Hiçbir dinleme kesiti, dinleyerek ya da ölçüme bakarak değiştirilmez veya yeniden üretilmez. Teknik bir hata olursa (sessiz dosya, NaN, yarıda kesilme) kesit yeniden üretilir ve log'a yazılır.
