# Ön kayıt: hazır model pilotu (ACE-Step 1.5 + LoRA)

21 Kasım 2026'da, hiçbir ACE-Step çıktısı (duman testi dahil) dinlenmeden ve ölçülmeden önce yazıldı. Bu dosya değişmez. SHA-256 özeti `uretim.log`'un ilk satırına yazılır. Değişiklik gerekirse ayrı bir dosyaya, gerekçesi ve tarihiyle yazılır.

## Veri

`dinleme/puanlar_<dinleyici>.csv`. 20 grup, grup başına 4 koşul (gercek, sifirdan, ace_sifir, ace_lora). Her kesit için melodi, kalite ve stil puanı (1–5). Yalnız dört koşulu ve üç soruyu da puanlanmış gruplar analize girer. 16'dan az tam grup varsa analiz yapılmaz.

## Testler

Her test, grup içinde eşleştirilmiş farklar üzerinde iki yönlü Wilcoxon işaretli sıra testidir (fark hep sıfırsa p = 1). Ana testler Holm düzeltmesiyle birlikte değerlendirilir (α = 0,05):

| Kod | Karşılaştırma | Soru | Rol |
|---|---|---|---|
| **A1** | ace_lora − ace_sifir | Stile uygunluk | Ana test: uyarlama |
| **A2** | ace_lora − sifirdan | Melodi | Ana test: 2. yol ile 1. yol |
| **A3** | ace_lora − sifirdan | Kalite | Ana test: 2. yol ile 1. yol |
| K1 | ace_lora − ace_sifir | Kalite | Koruma: ortalama fark ≥ −0,5 olmalı |
| E1 | Ezberleme | — | Koruma (aşağıda) |

Ayrıca raporlanır, karar vermez: Bütün koşulların her sorudaki ortalaması. ace_sifir − sifirdan (melodi, kalite, stil). Her koşulun gercek'e farkı. Ölçümler (nota değişimi, ton netliği, sessiz pay, CLAP stil doğruluğu).

**E1 (ezberleme):** Her kesitin LoRA eğitim kesitlerine en yüksek CLAP kosinüs benzerliği. Gerçek validation kesitlerinin aynı değerlerinin 99. yüzdeliği eşik alınır. 40 ace_lora kesitinin %20'sinden fazlası (9 ya da daha fazla kesit) bu eşiği geçerse ezberleme var sayılır. Bu durumda dinleme sonucu ne olursa olsun "uyarlanıyor" denmez.

## Karar

| Sonuç | Karar |
|---|---|
| A1 anlamlı ve pozitif (Holm p < 0,05, ortalama fark > 0), K1 ve E1 geçiyor | **Uyarlanıyor.** Tam ACE-Step eğitimi planlanır: bütün train seti, mühürlü stil payları, aynı ayarlar. Stable Audio 3 B bölümü aynı protokolle çalıştırılır |
| A1 anlamlı değil, ama ace_lora'nın stil ortalaması ≥ ace_sifir'inki, K1 ve E1 geçiyor | **Kısmi.** Tek bir önceden belirlenmiş yeniden deneme yapılır: epoch sayısı iki katı (≤ 16 saat), başka her şey aynı. O da A1'i geçmezse LoRA bırakılır. 2. yolda arayüze ace_sifir girer, Stable Audio 3 B bölümü denenir |
| A1 anlamlı ve negatif ya da ace_lora'nın stil ortalaması < ace_sifir'inki | **Uyarlanmıyor.** Bu ayarla LoRA bırakılır. Stable Audio 3 B bölümü denenir |
| K1 geçmiyor (ace_lora kalitesi ace_sifir'den 0,5'ten fazla düşük) | **Bozulma.** Uyarlama iddia edilmez. Kaybın eğrisi ve öğrenme hızı incelenir. Ayarlar değiştirilecekse yeni ön kayıt yazılır |
| E1 geçmiyor | **Ezberleme.** Uyarlama iddia edilmez. Veri artırılır ya da epoch azaltılır, yeni ön kayıt yazılır |

A2 ve A3, 2. yol ile 1. yolun karşılaştırmasıdır. Uyarlama kararını değiştirmezler, ayrı raporlanırlar:

- İkisi de anlamlı ve pozitif: "ince ayarlı hazır model, sıfırdan modelden melodi ve kalitede önde".
- Biri anlamlı: Yalnız o boyut için iddia.
- Hiçbiri anlamlı değil: "fark gösterilemedi". Bu, fark olmadığı anlamına gelmez.

## Sabit tutulanlar

Kullanılan adaptör son epoch'tur. Üretim ayarları (8 adım, shift 3, seed = 1000 + istem sırası) iki ACE koşulunda aynıdır. 20 dinleme grubu, istemlerden her stilin ilk 2'sidir. Hiçbir dinleme kesiti, dinleyerek ya da ölçüme bakarak değiştirilmez veya yeniden üretilmez. Teknik bir hata olursa (sessiz dosya, NaN, yarıda kesilme) yeniden üretilir ve `uretim.log`'a yazılır.
