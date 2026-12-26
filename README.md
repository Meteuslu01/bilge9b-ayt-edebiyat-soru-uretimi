# Bilge-9B ile AYT Edebiyat Soru Üretimi (RAG & Karşılaştırmalı Deney)

Bu repo, TÜBİTAK BİLGEM tarafından yayımlanan **Bilge-9B** dil modeli ailesini kullanarak telifsiz bir Türk edebiyatı bilgi tabanından (**42 kart, 14 ana başlık**) otomatik sınav sorusu üretmeyi ve **3 farklı iterasyonda hata teşhisi → iyileştirme** sürecini belgelemektedir.

![Bilge-9B v1 vs v3 vs v4 Karşılaştırma Grafiği](results/karsilastirma_v1_v3_v4.png)

## Tek Bakışta Sonuçlar

| Deneme | Model | Toplam Soru | Format Geçerli | Tablo (`\|`) Sızıntısı | Çöp / İlgisiz |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1 Baseline** | `BILGEM-AI/Bilge-9B-base` (çoktan seçmeli) | 100 | 7 (%7,0) | 91 (%91,0) | 10 (%10,0) |
| **v3 Base Klasik** | `BILGEM-AI/Bilge-9B-base` (açık uçlu) | 84 | 11 (%13,1) | 0 (%0,0) | 3 (%3,6) |
| **v4 Instruct (Ham Parser)** | `merterbak/Kivilcim-Bilge-9B-Instruct-TR` | 84 | 77 (%91,7) | 0 (%0,0) | 0 (%0,0) |
| **v4 Instruct (Tek-Satır Regex)** | `merterbak/Kivilcim-Bilge-9B-Instruct-TR` | 84 | **84 (%100,0)** | **0 (%0,0)** | **0 (%0,0)** |

## Projenin Amacı ve Kullanılan Teknolojiler

- **Amaç:** Ücretsiz Google Colab T4 GPU (15–16 GB VRAM) ortamında yerel/açık ağırlıklı Türkçe modellerle RAG (Retrieval-Augmented Generation) destekli, kaynaklandırmalı ve telifsiz AYT Edebiyat soruları üretmek; ham temel model (`base`) ile talimat ayarlı (`instruct`) model arasındaki kalite farkını sayısal olarak ölçmek.
- **Modeller:**
  - `BILGEM-AI/Bilge-9B-base` — TÜBİTAK BİLGEM'in resmî temel (pre-trained) modeli (**v1 ve v3** deneylerinde kullanıldı).
  - `BILGEM-AI/Bilge-embedding-1B` — Bilgi kartlarını vektörleştirme, kaynak uyumu ve tekrar kontrolü.
  - `merterbak/Kivilcim-Bilge-9B-Instruct-TR` — *Not: TÜBİTAK'ın resmî sürümü değil; `Bilge-9B-base` temel modeli üzerine bağımsız geliştirici `merterbak` tarafından Türkçe SFT + DPO uygulanmış topluluk ince ayar (fine-tune) sürümüdür.* (**v4** deneyinde Base → Instruct geçişinin etkisini ölçmek için kullanıldı.)
- **Altyapı:** Google Colab (T4 GPU), 4-bit NF4 niceleme (`bitsandbytes`), `transformers>=5`, Google Drive kalıcı kayıt.

## 3 Denemelik Gelişim Süreci

### Deneme 1 — `v1 Baseline` (Çoktan Seçmeli, `Bilge-9B-base`)
- **Ne yaptık:** Ham `Bilge-9B-base` modelinden 5 şıklı (A–E) çoktan seçmeli soru üretmesi istendi; prompt içinde *"kesinlikle tablo (`|`) çizme"* şeklinde negatif bir talimat yer alıyordu.
- **Nerede hata yaptık:** Çıktıların **%91,0'ında Markdown tablo sızıntısı** oluştu, yalnızca **7/100 (%7,0)** soru geçerli formatta ayrıştırılabildi ve **10/100 (%10,0)** çıktıda konu dışı/web gürültüsü görüldü.
- **Teşhis:** Base modellerde negatif talimatlar ters tepebilir; ayrıca sohbet/talimat eğitimi olmayan bir model katı şık yapısını (A–E) güvenilir şekilde üretemez.

### Deneme 2 — `v3` (Klasik Açık Uçlu, `Bilge-9B-base`)
- **Ne yaptık:** Negatif *"tablo çizme"* uyarısını kaldırdık, `StoppingCriteria` ekledik ve formatı çoktan seçmeliden **klasik açık uçlu soru-cevaba** çevirdik (42 kart × 2 = 84 soru).
- **Nerede ilerledik:** Tablo sızıntısı **%91,0 → %0,0** seviyesine indi ve çöp içerik **%3,6**'ya geriledi.
- **Nerede takıldık:** Format geçerliliği yalnızca **11/84 (%13,1)** oldu ve halüsinasyonlar sürdü (yazar/eser uydurma, yanlış dönem eşleştirme).

### Deneme 3 — `v4` (Sıkı RAG + Instruct, `Kivilcim-Bilge-9B-Instruct-TR`)
- **Neden başarılı olduk:**
  1. **Base → Instruct geçişi:** ChatML (`<|im_start|>` / `<|im_end|>`) şablonuyla talimat takibi sağlandı.
  2. **Kritik `repetition_penalty=1.0` ayarı:** `1.05` / `1.10` gibi tekrar cezaları Türkçenin sondan eklemeli yapısını ve `<|im_end|>` sonlandırmasını bozduğu için `1.0` kullanıldı (`temperature=0.6`, `top_p=0.9`).
  3. **Sıkı RAG `Kaynak:` zorunluluğu:** Modelden yalnızca verilen karttan soru-cevap üretmesi ve dayandığı ifadeyi karttan birebir alıntılaması istendi.
- **Sonuç:** Ham parser ile **77/84 (%91,7)**, tek satır `Soru: ... Cevap: ... Kaynak: ...` çıktıları da kapsandığında **84/84 (%100,0)** geçerli soru-cevap elde edildi (**%0,0** tablo, **%0,0** çöp, ortalama **14,74 sn/soru**). 81/84 kayıtta `Kaynak:` alıntısı yer aldı.

## Başarısız ve Başarılı Çıktı Örnekleri

### Başarısız Örnekler (`v1` ve `v3`)

- **`v1` — Tablo (`|`) sızıntısı ve bozuk şık biçimi:**
  ```text
  SORU: Aşağıdakilerden hangisi edebiyatın tanımı ile ilgili değildir?

  |   |    |
  |---|----|
  |A)| İnsan gerçekliğini sezgiye dayalı yöntemlerle kuran etkinliğidir.|
  |B)|
  |---|
  [C]| Estetik haz uyandırmayı amaçlayan yaratım sürecidir|
  ```
- **`v3` (`dunya_01_k2`) — Eser ve yazar halüsinasyonu:**
  > **Soru:** Batı edebiyatında Donkişotu kim yazmıştır?
  > **Cevap:** Batı Edebiyatında *La Mancha'lı Şövalye* olarak da bilinen **Araba sevdalıları**, Miguel de Unalmaz tarafından yazılmıştır.
- **`v3` (`milli_01_k1`) — İsim bozulması:**
  > **Soru:** Milli edebiyat döneminde İstanbul Türkçesinin yazına girmesi için mücadele eden üç isim kimlerdir?
  > **Cevap:** Ziya Gökalp, **Ali Cânıp Yâdim**, **Ömer Seyfî**
- **`v3` (`akim_02_k1`) — Yanlış filozof adı:**
  > **Cevap:** **c - Augustin de Mably** *(beklenen: Auguste Comte)*

### Başarılı Örnekler (`v4 Instruct` — Aynı Kartlar)

- **`v4` (`dunya_01_v4_1`):**
  > **Soru:** Dünya edebiyatında modern romanın ilk örneği ile modern hikâyenin ilk örneği hangi eserlerdir ve bu iki eserin yazarları kimlerdir?
  > **Cevap:** İlk modern roman Cervantes'in Don Kişot'u, ilk modern hikâye ise Boccaccio'nun Decameron'udur.
  > **Kaynak:** "Cervantes'in yazdığı Don Kişot, dünya edebiyatının ilk modern romanı sayılır; Boccaccio'nun Decameron'u ise ilk modern hikâye (öykü) örneğidir."
- **`v4` (`milli_01_v4_1`):**
  > **Soru:** Millî Edebiyat döneminin öncüleri kimlerdir ve bu hareketin temel ilkeleri nelerdir?
  > **Cevap:** Ziya Gökalp, Ali Canip Yöntem ve Ömer Seyfettin öncülüğünde gelişen bu hareketin temel ilkeleri, Türkçedeki Arapça-Farsça tamlamaların atılması, konuşma dilinin yazı dili olması ve şiirde hece ölçüsünün benimsenmesidir.
  > **Kaynak:** "Ziya Gökalp, Ali Canip Yöntem ve Ömer Seyfettin öncülüğündeki bu harekette Türkçedeki Arapça-Farsça kurallı tamlamaların atılması, konuşma dilinin (İstanbul Türkçesi) yazı dili olması ve şiirde hece ölçüsünün benimsenmesi savunulmuştur."
- **`v4` (`akim_02_v4_1`):**
  > **Soru:** Realizm ve Natüralizm akımlarını birbirinden ayıran temel farklar nelerdir ve bu farklar hangi eserlerde somutlaşmıştır?
  > **Cevap:** Realizmde gözlem ve tarafsızlık öne çıkarken, Natüralizmde determinizm, soyaçekim ve çevre şartları belirleyicidir.
  > **Kaynak:** "Realizmde gözlem ve tarafsızlık; natüralizmde ise deney, soyaçekim, determinizm ve çevre şartları belirleyicidir."

### Bilinen Sınırlılık (Dürüst Hata Notu)

Biçimsel kalite %100'e ulaşsa da ince kavramsal hatalar tamamen sıfırlanmış değildir. Örneğin `v4` (`siir_02_v4_1`) çıktısında model redif için *"görevleri farklı olan ses benzerliği"* yazmıştır; oysa redif **aynı anlam ve görevdeki** ek/sözcük tekrarıdır. Bu nedenle üretilen soru bankası yayınlanmadan önce mutlaka kısa bir insan kontrolünden geçirilmelidir.

## Klasör Yapısı

```text
bilge9b-ayt-edebiyat-soru-uretimi/
├── README.md
├── LICENSE
├── .gitignore
├── notebooks/
│   ├── 01_bilge9b_baseline_v1_coktan_secmeli.ipynb
│   ├── 02_bilge9b_v3_klasik_base.ipynb
│   ├── 03_bilge9b_v4_instruct_rag.ipynb
│   └── 04_kivilcim_bilge9b_interaktif_test.ipynb
├── data/
│   └── ayt_edebiyat_bilgi_tabani.json
└── results/
    ├── v1_baseline_100_soru.json
    ├── v3_base_klasik_84_soru.json
    ├── v4_instruct_84_soru.csv
    └── karsilastirma_v1_v3_v4.png
```

## Nasıl Çalıştırılır? (Google Colab)

1. `notebooks/03_bilge9b_v4_instruct_rag.ipynb` dosyasını Google Colab'a yükleyin.
2. **Runtime → Change runtime type → T4 GPU** seçeneğini açın.
3. Hugging Face erişim anahtarınızı (gerekirse) Colab **Secrets** bölümüne `HF_TOKEN` adıyla ekleyin.
4. `data/ayt_edebiyat_bilgi_tabani.json` dosyasını Google Drive'da `/MyDrive/bilge_ayt_edebiyat/` klasörüne yükleyip hücreleri sırayla çalıştırın.

## Lisans ve Telif Notu

- Bu depodaki kodlar MIT Lisansı ile paylaşılmaktadır.
- `data/ayt_edebiyat_bilgi_tabani.json` telifsiz ansiklopedik özetlerden oluşmaktadır.
- Depoda hiçbir model ağırlığı bulunmamaktadır; **Bilge-9B** ve türevi modeller **TÜBİTAK BİLGEM Bilge Community License 1.0** kapsamındadır.
