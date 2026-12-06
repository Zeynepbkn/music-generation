# Deney (plan): Transformer'a yalnızca train setinde ton kaydırma

**Durum:** Planlandı (17 Kasım 2026). Hiçbir şey çalıştırılmadı.

## Soru

Train parçalarının ±1–3 yarım ton kaydırılmış kopyaları Transformer'ın eğitimine eklenirse validation kaybı düşer mi, üretilen müzikte melodi daha iyi duyulur mu?

## Dayanak

- `transformer_style10_yari_veri`: Veri yarıya inince kayıp 0,63 nat kötüleşti. Sonuç: **veri önemli**.
- Ton kaydırma, stil etiketini değiştirmeden melodiyi yeni tonlarda gösterir. Bu yüzden müzik için en uygun çoğaltma yöntemidir.
- B8 (ezberleme) ve B9 (melodi Transformer'da kayboluyor), çözümün Transformer tarafında ve veri miktarında olduğunu gösteriyor.

## Kurallar

- **Yalnızca train.** Validation ve test kilitli (`frozen_splits.py`). Kaydırma betiği parçaları `load_split(..., "train")` ile okur, başka bir split verilirse hata verir. Validation kaybı her iki modelde de kaydırılmamış token'larla ölçülür.
- **Mel istatistikleri değişmez.** Kaydırılmış mel'ler mevcut `data/cache/mel_stats.npz` ile normalize edilir.
- **VQ-VAE, renderer ve Vocos yeniden eğitilmez.** Yalnızca Transformer değişir.

## Adımlar

### Adım 0: Kaydırılmış token'ları üret (yeni betik: `src/data/export_shifted_tokens.py`)

Her train parçası ve her k ∈ {−3, −2, −1, +1, +2, +3} için:

1. `preprocess.load_clean` ile ses okunur. Bu, mevcut mel'leri üreten zincirle aynı.
2. Ton kaydırılır; süre değişmez. Araç Adım 0b'deki karşılaştırmayla seçilir:
   - **librosa:** `librosa.effects.pitch_shift(y, sr=22050, n_steps=k, res_type="soxr_hq")`. Phase vocoder kullanır, vuruşları (transient) yayabilir.
   - **Rubber Band:** `pyrubberband.pitch_shift(y, 22050, n_steps=k)`. Vuruşları korur. Windows'ta `pip install pyrubberband` yetmez; `rubberband.exe` (rubberband-cli) indirilip PATH'e eklenmelidir. Şu an kurulu değil.
3. `preprocess.log_mel` ile mel hesaplanır ve mevcut istatistiklerle normalize edilir.
4. `export_tokens.encode_track` ile `vqvae_rvq4_x4_main` token'larına çevrilir.
5. Sonuç `data/cache/tokens/vqvae_rvq4_x4_main_ton{k:+d}/<track_id>.npy` olarak kaydedilir. Mel diske yazılmaz.

- Disk: 6 kopya × ~140 MB ≈ 0,9 GB.
- Süre: 199 saat × 6 ≈ 1.200 saat ses. Önce 20 parçalık pilotla hız ölçülür. Tahmin, 7 işçiyle birkaç saat.
- Önce yeni train parçalarının kaydırılmamış token'ları tamamlanır: `python src/data/export_tokens.py --splits train validation`. Betik var olan dosyaları atlar.

### Adım 0b: Ön kontrol (kapı)

Train setinden her stilden 2 parça (20 parça) seçilir. k = −3 ve +3 için kaydırma **hem librosa hem Rubber Band** ile yapılır ve aşağıdaki kontroller iki araç için ayrı ayrı uygulanır.

- **Kaydırma doğru mu?** (`shift_corr`) Kaydırılmış sesin mel kroması, orijinalin k adım döndürülmüş kromasıyla karşılaştırılır. Korelasyon ortalaması ≥ 0,8 olmalı.
- **VQ-VAE notaları koruyor mu?** (`vq_chroma`) VQ-VAE yeniden kurmasının kroması, girdisinin kromasıyla karşılaştırılır. Kaydırılmış seste bu korelasyon, kaydırılmamış sese göre en fazla 0,03 düşebilir.
- **Token kalitesi bozuluyor mu?** (`vq_l1_db`) VQ-VAE'nin yeniden kurma L1'i (dB), kaydırılmamışa göre en fazla +0,3 dB kötüleşebilir.

Not: İlk taslakta kroma ölçütü "VQ-VAE + renderer çıktısı ile orijinalin döndürülmüş kroması" olarak yazılmıştı. Bu ölçü kaydırmanın hatasını VQ-VAE'nin kendi kaybıyla karıştırır (kaydırılmamış seste bile ~0,85). Bu yüzden, hiçbir sonuç görülmeden önce, betik (`src/eval/pitch_shift_check.py`) yazılırken yukarıdaki iki ayrı ölçüye bölündü. Bütün ölçümler VQ-VAE decoder'ıyla yapılır; renderer yalnızca dinleme kesitlerinde kullanılır.
- **Kulak kontrolü:** 6 kesit (orijinal / −3 / +3) renderer + Vocos'tan geçirilir. Kesitlerin en az ikisi lofi ya da elektronik olur. Her kesitte librosa ve Rubber Band hâlleri kör sırayla dinlenir. "Fazlı/metalik" ses ve yumuşamış ya da yayılmış davul vuruşları puanlanır (1–5).

**Araç seçimi:** Rubber Band, kulak kontrolünde ortalama en az 0,5 puan daha iyiyse ve ölçümlerde librosa'dan kötü değilse Rubber Band kullanılır. Aksi hâlde kurulum gerektirmeyen librosa kalır.

Kapı geçilmezse k aralığı ±2'ye daraltılıp kontrol tekrarlanır. ±2'de de geçilmezse deney kapanır.

Çalıştırma: `python src/eval/pitch_shift_check.py --shifts -2 2 --out-dir experiments/transformer_style10_ton_kaydirma/on_kontrol_pm2`, dinlemeden sonra aynı komut `--analyse` ile.

**±3 sonucu (17 Kasım 2026, `on_kontrol_pm3/`): kapı ölçümlerde geçilmedi, dinleme yapılmadı.**

| | shift_corr (≥ 0,80) | vq_chroma düşüşü (≤ 0,03) | vq_l1 artışı (≤ 0,3 dB) | 30 sn için süre |
|---|---|---|---|---|
| librosa −3 | 0,782 ✗ | 0,102 ✗ | 0,67 ✗ | 0,11 sn |
| librosa +3 | 0,813 | −0,014 | 0,12 | 0,14 sn |
| Rubber Band −3 | 0,927 | 0,055 ✗ | 0,51 ✗ | 0,45 sn |
| Rubber Band +3 | 0,932 | −0,007 | 0,38 ✗ | 0,55 sn |

Kaydırılmamış referans: vq_chroma 0,851, vq_l1 3,05 dB. Rubber Band notaları librosa'dan belirgin biçimde daha doğru kaydırıyor (0,93 / 0,78–0,81; en kötü parça 0,70 / 0,51). İki araçta da 3 yarım ton aşağı kaydırılan ses VQ-VAE için fazla yabancı kalıyor.

**±2 sonucu (17 Kasım 2026, `on_kontrol_pm2/`): yine geçilmedi, ama nedeni kaydırma miktarı değil.**

| | shift_corr | vq_chroma düşüşü | vq_l1 artışı |
|---|---|---|---|
| librosa −2 | 0,802 | 0,051 ✗ | 0,59 ✗ |
| librosa +2 | 0,805 | 0,000 | 0,07 |
| Rubber Band −2 | 0,950 | 0,026 | 0,49 ✗ |
| Rubber Band +2 | 0,936 | 0,001 | 0,29 |

L1 artışı −2'de de −3'teki kadar büyük (0,49 / 0,51), yani kaydırma miktarıyla küçülmüyor. Teşhis (5 parça, Rubber Band): 9 kHz altında L1 artışı −2 ve +2 için benzer (+0,2–0,4 dB). Fark yalnızca 9 kHz üstünde. Aşağı kaydırmada bu bant boşalıyor (lofi −36 → −65 dB, other −39 → −65 dB), üst bant L1'i 2,5–3,0'dan 6,6–7,9 dB'e çıkıyor.

Nedeni işlem sırası. Ses önce 22.050 Hz'e indirilip sonra aşağı kaydırılınca 11.025 · 2^(k/12) Hz ile 11.025 Hz arası boş kalıyor. Gerçek veride böyle boğuk bir ses yok; bu kopyalarla eğitim B2'yi (boğukluk) artırırdı.

**Düzeltme:** Ton, kaynak dosyanın örnekleme hızında (44,1 / 48 kHz) kaydırılıyor, sonra 22.050 Hz'e iniliyor (`pitch_shift.load_clean_shifts`). Böylece 11 kHz üstündeki içerik aşağı inip bandı dolduruyor. Sessizlik kırpma aralıkları kaydırılmamış sesten alınıyor, bu yüzden mel uzunlukları orijinalle aynı kalıyor. Eşikler değişmedi.

Bu düzeltme ±2 sonuçları görüldükten sonra yapıldı. "±2'de geçilmezse deney kapanır" kuralı, başarısızlığın kaydırma miktarından geleceği varsayımıyla yazılmıştı. Teşhis başarısızlığın bir işlem hatasından geldiğini gösterdiği için ±2 yeni sırayla aynı eşiklerle bir kez daha ölçülüyor (`on_kontrol_pm2_kaynak/`). Bu da geçmezse deney kapanır. İlk iki çalıştırma `--after-resample` ile yeniden üretilebilir.

**±2, kaynakta kaydırma (17 Kasım 2026, `on_kontrol_pm2_kaynak/`): ölçümler**

| | shift_corr | vq_chroma düşüşü | vq_l1 artışı | üst bant (>9 kHz) | parça başına süre (2 kaydırma) |
|---|---|---|---|---|---|
| orijinal | — | — | — | −52,6 dB | — |
| librosa −2 | 0,834 | 0,009 | 0,08 | −54,0 dB | 2,2 sn |
| librosa +2 | 0,844 | −0,005 | 0,23 | −52,4 dB | 2,2 sn |
| Rubber Band −2 | 0,939 | 0,006 | 0,10 | −54,1 dB | 17,7 sn |
| Rubber Band +2 | 0,934 | −0,008 | 0,32 ✗ | −52,5 dB | 17,7 sn |

Düzeltme işe yaradı: −2'deki L1 artışı 0,49'dan 0,10'a indi, üst bant artık boşalmıyor. librosa bütün ölçüm eşiklerini geçiyor. Rubber Band notaları yine daha doğru kaydırıyor (0,94 / 0,83–0,84), ama +2'de L1 artışı 0,32 ile eşiği (0,3) 0,02 aşıyor. Eşik değiştirilmiyor. Araç seçimi kör dinlemeyle yapılacak (`--analyse`). Dinleme Rubber Band'i seçerse kapı, yazıldığı hâliyle, bu 0,02 yüzünden geçilmemiş sayılır; o durumda librosa ile devam edip etmeme kararı ayrıca verilecek.

**Kör dinleme ve karar (17 Kasım 2026, 12 grup, tek dinleyici; `on_kontrol_sonuc.json`)**

Doğallık ortalamaları: orijinal 4,25, librosa 3,50, Rubber Band 3,58. Rubber Band − librosa farkı +0,08 (6 grupta yüksek, 1'de eşit, 5'te düşük; Wilcoxon p = 0,96), yani fark yok. İki lofi grubunda Rubber Band daha iyi puan aldı (5 / 4 ve 4 / 3), ama iki grupla bir sonuç çıkarılamaz.

**Karar: kapı geçildi. Araç librosa, kaydırma kaynak örnekleme hızında, aralık ±2.** librosa bütün ölçüm eşiklerini geçiyor, kulakta orijinalden 0,75 puan geride (sınır 1,0) ve Rubber Band'den yaklaşık 8 kat hızlı. Train kopyaları: k ∈ {−2, −1, +1, +2}. ±1, ±2'den daha küçük bir kaydırma olduğu için ayrıca ölçülmedi.

**Kullanıcı kararıyla değişiklik (17 Kasım 2026): araç Rubber Band.** Kulakta iki araç arasında fark yok. Rubber Band notaları belirgin biçimde daha doğru kaydırıyor (shift_corr 0,94 / 0,84) ve projenin asıl sorunu melodinin kaybolması (B9). İki lofi grubunda da Rubber Band öndeydi. Bilinerek kabul edilen sapmalar:
- +2'de vq_l1 artışı 0,32, yazılı eşiği (0,3) 0,02 aşıyor;
- token üretimi librosa'ya göre yaklaşık 8 kat yavaş.

Çalıştırma: `python src/data/export_shifted_tokens.py --tool rubberband --shifts -2 -1 1 2`. Kayıt: `ton_kaydirma_uretim.log`.

### Adım 1: Kod değişikliği (`src/data/token_dataset.py`) — uygulandı, 17 Kasım 2026

Deneme (o an kopyası hazır 37 parça, 10.000 pencere): orijinal %49,5, kopyalar %12,3 / %12,7 / %12,7 / %12,9. `train=False` yalnızca orijinali okuyor. Bir kopya eksikse eğitim başlamadan hata veriyor. Blok yoksa davranış eskisiyle aynı.

Config'e isteğe bağlı bir blok eklenir:

```yaml
data:
  pitch_shift:
    token_dirs: [data/cache/tokens/vqvae_rvq4_x4_main_ton-3, ..., data/cache/tokens/vqvae_rvq4_x4_main_ton+3]
    prob: 0.5        # pencerelerin yarısı orijinal, yarısı rastgele bir kaydırmadan
```

- Yalnızca `train=True` iken çalışır. Validation her zaman `token_dir` kullanır.
- Blok yoksa davranış bugünküyle bire bir aynıdır, eski config'ler değişmez.
- Bir kopya eksikse eğitim hata verir; sessizce orijinale dönmez.
- Kaydırma uzunluğu değiştirmez, bu yüzden pencere seçimi ve `seconds` koşulu aynı kalır.

### Adım 2: İki eğitim

Train seti `transformer_style10` zamanındaki 2.310 parçadan 3.001 parçaya (202,6 saat, 17 Kasım 2026) büyüdü. Bu yüzden eski sayılarla karşılaştırma yapılamaz; yeni bir taban eğitimi gerekiyor.

| Deney | Config | Fark |
|---|---|---|
| `transformer_style10_veri3001` (taban) | `transformer_style10/config.yaml` kopyası | Yalnızca güncel train seti |
| `transformer_style10_ton_kaydirma` (aday) | Tabanın kopyası | + `pitch_shift` bloğu |

- İkisinde de seed 0 ve `patience: 8`, `max_steps: 100000`. Çoğaltılmış veriyle erken durma daha geç gelebilir. 60.000 adımlık sınır adayı kesmesin diye iki eğitimin sınırı birlikte yükseltilir.
- Tahmini süre: eğitim başına ~4,5–7,5 saat (RTX 5060 Ti, style10 60.000 adımı 4,6 saatte bitirdi).

### Adım 3: Ölçüm ve dinleme

1. **Validation kaybı:** Toplam ve seviye başına (0. seviye melodi için en önemlisi). `best.pt` ile.
2. **Ses ölçümleri:** `transformer_diagnostics.py --checkpoint ... --wavs-per-style 4`. Nota değişimi ton netliğiyle birlikte raporlanır; sessizlik de raporlanır.
3. **Ezberleme (B8):** Üretimlerin train'e en yakın komşu benzerliği tabanla karşılaştırılır.
4. **Kör dinleme:** 40 grup (stil başına 4 prompt), her grupta taban ve aday rastgele sırada. Soru: "Melodi ne kadar duyuluyor?" 1–5. Sayfa `listening_server.py` ile sunulur.

### Adım 4: Karar

Karar kuralı eğitim başlamadan önce `on_kayit_karar_kurali.md` dosyasına yazılır, SHA-256 özeti `train.log`'a düşer. Önerilen kural:

| Sonuç | Karar |
|---|---|
| Aday validation kaybı ≥ 0,02 nat daha iyi **ve** dinlemede aday − taban > 0 (Wilcoxon, iki yönlü, p < 0,05) | Ton kaydırma bundan sonraki Transformer eğitimlerinde varsayılan olur |
| Kayıp daha iyi, dinlemede fark gösterilemedi | Kısmi. Kaydırma tutulur (maliyeti yok), ama melodi iyileşmesi iddia edilmez |
| Kayıp tabandan kötü (≥ +0,02 nat) ya da fark yok | Kapanır. Sonraki adım Ç9 (dropout 0,2) |

## Sonrası (yalnızca sonuç olumluysa)

- Aralık ve oran taraması: ±5 yarım ton, `prob` 0,3 / 0,7.
- Ç9 (dropout 0,2), ton kaydırma açıkken. Ç9 "veri büyütüldükten sonra" diye bekletiliyordu.
- Hafif tempo germe (±%5). Bu, `seconds` koşulunu etkiler ve ayrı bir deney gerektirir.
- Bulgular `docs/makale_deneyler.md` dosyasına eklenir.

## Bilinen riskler

- **Davullar da kayar:** ±3 yarım tonda tını hafif değişir; phase vocoder vuruşları da yayabilir. Ön kontroldeki kulak kontrolü ve librosa ile Rubber Band karşılaştırması bunu yakalamak için var.
- **Train seti büyürse:** Eğitimden önce yeni parça eklenirse taban deneyinin adı ve parça sayısı güncellenir. İki eğitim aynı train setiyle yapılmalıdır.
- **Kopyalar bağımsız değil:** Aynı parçanın 7 hâli 7 kat veri anlamına gelmez. Beklenen kazanç yarı-veri deneyindeki 0,63 nat'tan çok daha küçük.
- **Stil-ton ilişkisi:** Bazı stillerin tipik tonları bozulabilir. Kaydırma ±3 ile sınırlı olduğu için bunun küçük kalması bekleniyor.
