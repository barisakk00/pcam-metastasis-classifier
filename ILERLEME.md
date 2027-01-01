# İlerleme Kaydı

Son güncelleme: **2 Ocak 2027**

## Sürüm ve geliştirme durumu

- Yayımlanmış bir sürüm veya tag yok; proje kararlı sürüm değildir.
- İlk planlanan sürüm kilometre taşı `v0.1.0-beta.1`. Aşağıdaki geliştirmeler henüz bir sürüm olarak yayımlanmadı.
- Çalışılan dal: `main`.
- Mevcut aşama: aday CNN modellerini ve hiperparametreleri train/validation ayrımlarını koruyarak karşılaştırma.
- Güncel geçici ayar: **32 kanal, hız 0,001, ceza 0,0001**; iki-seed ortalama kaybı **0,335911**, ortalama accuracy **%85,46**. Sabit seed 42 temsilcisi `kanal32-hiz0_001-ceza0_0001`: kayıp 0,318780. En düşük tekil kayıp önceki hız 0,0003 / ceza 0,0001 / seed 42 kaydında (0,318141); ayar seçimi ortalamaya göre yapıldı. Nihai model/eşik seçilmedi.
- Bu bir görüntü parçası sınıflandırma projesidir; eğitim ve araştırma amaçlıdır, hasta tanısı veya klinik kullanım için uygunluk iddiası taşımaz.

## Gerçek commitler ve GitHub durumu

| Commit | Git kayıt tarihi | Mesaj |
| --- | --- | --- |
| a6d319b | 2026-12-11 | fix: make PCam downloads resumable and verify splits |
| bc98b8d | 2026-12-30 | docs: prepare project snapshot for private GitHub repository |
| 009358e | 2026-12-31 | feat: add preprocessing, training and validation workflows |
| 6f94adb | 2027-01-01 | feat: add validation metrics and error analysis |

Repo: [pcam-metastasis-classifier](https://github.com/barisakk00/pcam-metastasis-classifier). İlk push private olarak yapıldı.

İlk veri hazırlığı ve başlangıç dosyaları önceki commitlerde, ön işleme/eğitim/validation akışı `009358e` commit’inde kayıtlıdır. Ayrıntılı validation metrikleri ve hata analizi `6f94adb` commit’iyle public GitHub reposuna gönderildi. Bu commit’ten sonra tamamlanan ek aday, seed 43, eşik, weight decay ve sıralı hız/ceza karşılaştırmaları, bu kaydı içeren `feat: expand CNN validation and hyperparameter search` commit’i kapsamındadır. Sürüm veya tag yayını yapılmadı.

## Tamamlanan aşamalar

### Veri indirme ve bütünlük denetimi

- Resmî train, validation ve test ayrımları korundu; veriler birleştirilip rastgele yeniden bölünmedi.
- Dosyalar `data/raw/train/`, `data/raw/validation/` ve `data/raw/test/` klasörlerinde düzenlendi. Resmî `valid` dosya adları korunarak `validation/` klasörüne yerleştirildi.
- İndirmeye devam etme, HTTP byte aralığı kontrolü, eksik parça için yeniden deneme, yayıncı MD5 doğrulaması ve gzip açma akışı hazırlandı.
- 31 Aralık denetiminde eksik bulunan üç ayrımın etiket arşivleri ve açılmış dosyaları tamamlandı. Bu eksikliğin nedeni kesin olarak belirlenmedi.
- Dokuz kaynak dosyanın MD5 değerleri eşleşti. Altı gzip arşivinin CRC kontrolleri ve açılmış içeriklerin HDF5 dosyalarıyla SHA-256 karşılaştırmaları geçti.
- Bütün görüntüler okundu; şekil, veri tipi, ikili etiket ve metadata satır sayıları doğrulandı. Kaynak lamlar arasında ayrım kesişimi bulunmadı.
- Son tam denetimde 15 dosya, toplam **17.107.444.071 bayt** vardı; yarım indirme veya açma dosyası kalmadı. Arşivler yerelde korundu.

| Ayrım | Görüntü | Negatif | Pozitif | Kaynak lam |
| --- | ---: | ---: | ---: | ---: |
| Train | 262.144 | 131.072 | 131.072 | 216 |
| Validation | 32.768 | 16.399 | 16.369 | 54 |
| Test | 32.768 | 16.391 | 16.377 | 129 |

### Ortam, inceleme ve veri yükleme

- Yerel Python 3.14.0 ortamı, PyTorch `2.11.0+cu128` ve NVIDIA RTX 5060 Laptop GPU ile çalıştırıldı; doğrudan bağımlılıklar `requirements.txt` içinde sabitlendi.
- Eğitim sınıf dağılımı ve etiketli örnek görüntüler incelendi. Görüntüler 96 × 96 RGB; pozitif etiket merkezdeki 32 × 32 bölgeye göre tanımlı.
- `PCamDataset`, HDF5 görüntülerini ihtiyaç oldukça okuyor; görüntülerin tamamı belleğe alınmıyor.
- Pikseller 0–1 aralığına, boyutlar HWC’den CHW’ye çevriliyor; görüntü ve etiketler `float32` olarak hazırlanıyor.
- Yalnızca train örneklerinde rastgele 90° katlarında döndürme ve yatay çevirme uygulanıyor.
- Batch boyutu 64; train karıştırılıyor, validation sırası korunuyor. Windows notebooku için `num_workers=0` kullanılıyor.
- Batch şekilleri `(64, 3, 96, 96)` ve `(64,)` olarak doğrulandı. Görüntü–etiket eşleşmesi, piksel dönüşümü, son kısmi batch ve tekrarlanabilirlik kontrolleri yapıldı.

### CNN, eğitim ve kayıtlı durumdan devam etme

- Üç evrişim/ReLU/havuzlama bloğu ve tek logit çıkışı olan başlangıç CNN’i oluşturuldu. `base_channels`, katman genişliklerini belirliyor.
- Eğitimde `BCEWithLogitsLoss` ve Adam kullanılıyor. Validation sırasında `eval` modu ve gradyansız hesaplama uygulanıyor.
- Her tamamlanan epoch’un train/validation kayıp ve accuracy değerleri kaydediliyor.
- Son model, optimizer, toplam epoch, geçmiş ve PyTorch/CUDA/loader rastgelelik durumları saklanıyor; yeni çalıştırma kayıtlı durumdan devam edebiliyor.
- En iyi validation kaybına sahip model ayrı tutuluyor; daha kötü bir epoch bu modeli değiştirmiyor. Dosyalar geçici dosya üzerinden atomik güncelleniyor.
- İlk, eski `baseline_cnn.pt` dosyasında optimizer bulunmuyordu. Bu eski kayıtla devam etmek yeni optimizer gerektirir; yeni karşılaştırma deneyleri ilk epoch’tan itibaren tam durum kaydı kullanıyor.

### Notebook ve kod düzeni

| Dosya | Kullanım |
| --- | --- |
| [download_check.ipynb](notebooks/download_check.ipynb) | Veri indirme, dosya bütünlüğü ve ayrım kontrolleri |
| [preprocess.ipynb](notebooks/preprocess.ipynb) | Eğitim verisini inceleme, ön işleme ve batch hazırlığı |
| [validation.ipynb](notebooks/validation.ipynb) | Adayları train ile eğitme, validation ile karşılaştırma ve kayıp eğrileri |

Tekrar kullanılabilir kod `src/pcam_classifier/` içinde tutuluyor. Deney adları, değiştirilen değerleri içeren kısa Türkçe etiketler kullanıyor; değişken ve modül adları İngilizce kaldı. `configs`, deney çağrısından hemen önce oluşturuluyor. Çıktılar kullanılan hedefi, kayıtlı epoch’u ve eğitimin neden atlandığını gösteriyor.

## Beş epoch’luk karşılaştırmanın sonuçları

Üç aday da aynı resmî train/validation kümeleri, seed 42 ve batch boyutu 64 ile karşılaştırıldı. Önce birer epoch, sonra üçer, son olarak beşer epoch tamamlandı. Son devam çalışmasında her adaya iki epoch eklendi; ilk üç epoch’un kayıtları değişmedi ve optimizer yeniden başlamadı.

| Deney | Tamamlanan epoch | En iyi epoch | En düşük validation kaybı | Bu epoch’taki accuracy |
| --- | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 5 | 3 | 0.355901 | %84.20 |
| kanal16-hiz0_001 | 5 | 2 | 0.377769 | %83.76 |
| kanal8-hiz0_001 | 5 | 3 | 0.380343 | %83.16 |

Tablo en düşük validation kaybına sahip epoch’u gösterir; son epoch’u veya yalnızca en yüksek accuracy’yi göstermez. `kanal16-hiz0_0003` beşinci epoch’ta %84,28 accuracy üretse de kaybı 0.361294 olduğundan üçüncü epoch’un daha düşük kayıplı modeli korundu.

Dördüncü ve beşinci epoch’lar hiçbir adayın önceki en düşük validation kaybını iyileştirmedi. Eğitim kaybı düşerken validation kaybının yükselmesi veya dalgalanması genelleme farkına işaret ediyor; nihai model seçimi henüz tamamlanmadı.

- Her deneyin ayarları ve kayıtları `models/weights/experiments/<deney-adı>/` içinde ayrı tutuluyor.
- `best.pt` en iyi modeli, `best_last.pt` devam durumunu, `best_history.json` bütün epoch ölçümlerini tutuyor.
- Genel sıralama `models/weights/experiments/comparison.json` içinde.
- Notebooktaki `epoch_budget` toplam hedef; tamamlanmış hedefi yeniden çalıştırmak ek eğitim başlatmıyor. Bütçe artırıldığında yalnızca eksik epoch’lar tamamlanıyor.
- Notebookun son kod hücresi kayıp eğrilerini çiziyor ve `reports/figures/validation_learning_curves.png` dosyasını kaydediyor. Bu hücre yalnızca kayıtları okur; eğitim başlatmaz.

## Doğrulamalar

- Eğitim ve deney altyapısının önceki doğrulamalarında **8 regresyon testi** geçti: eğitime devam etme, optimizer/geçmiş korunması, en iyi checkpoint’in korunması, kayıt kesintisi, deneylerin ayrılması, eşit bütçe ve tamamlanmış denemelerin tekrar kullanılmasını kapsıyor.
- Küçük geçici verilerle GPU’da yeni model ve optimizer oluşturularak devam etme kontrolü de geçti. Yazılım testleri gerçek PCam test ayrımını kullanmıyor.
- İndirme, ön işleme ve güncel validation notebookları sırasıyla 5, 7 ve 7 kod hücresiyle hatasız çalıştı.
- Son tam validation çalışmasında üç adayın da beş epoch’u tamamlandı; optimizer adım sayıları ve en iyi checkpoint’lerin geçmişle eşleşmesi doğrulandı.

## 1 Ocak 2027 — Ayrıntılı validation değerlendirmesi

Bu bölüm GitHub’a gönderilen `6f94adb` — `feat: add validation metrics and error analysis` commit’inin kapsamını kaydeder.

- `evaluation.py` ve `test_evaluation.py` eklendi; `scikit-learn==1.10.0` bağımlılığı sabitlendi.
- Üç adayın `best.pt` dosyaları validation kümesinin tamamında, 0,5 eşiğiyle değerlendirildi. Eğitim yapılmadı; checkpoint baytları ve beş epoch’luk geçmişler değişmedi.
- Precision, recall, specificity, F1, ROC-AUC, trapez PR-AUC, AP ve TN/FP/FN/TP sayıları hesaplandı. AP ile PR-AUC ayrı tanımlandı.
- Notebooka metrik tablosu, confusion matrix, ROC/PR eğrileri ve öndeki adayın dört false negative/dört false positive örneği eklendi. Kayıp eğrisi hücresi sonda korundu; toplam 12 kod hücresi başarıyla çalıştı.
- Öndeki aday `kanal16-hiz0_0003`: precision %88,15, recall %79,00, specificity %89,40, F1 0.833247, ROC-AUC 0.929836, PR-AUC 0.924488, AP 0.924497.
- Bu adayın confusion matrix sayıları: TN=14.660, FP=1.739, FN=3.437, TP=12.932. Küçük adayın recall’ı %81,81; FN=2.977 iken FP=2.542. Bu fark, accuracy’nin tek başına model davranışını özetleyemediğini gösteriyor.
- Son regresyon doğrulamasında toplam 11 test geçti. Testler gerçek PCam test ayrımını kullanmıyor.
- Metrikler yerelde `models/weights/experiments/validation_metrics.json` dosyasına, grafikler `reports/figures/` klasörüne kaydedildi. Örnekler en emin görünen hatalardan seçildi; temsili rastgele örneklem değildir. Skorlar kalibre edilmiş güven değerleri değildir.
- Test kümesi açılmadı; karar eşiği optimize edilmedi ve nihai model seçilmedi. Bu metrik aşaması tamamlandığında iki yeni aday henüz eğitilmemişti; sonraki karşılaştırma aşağıda kayıtlıdır.

## 1 Ocak 2027 — Ek kanal ve öğrenme hızı adayları

Bu aşama `6f94adb` sonrasındaki geliştirmedir; aşağıdaki validation taraması commit’i kapsamındadır.

- `kanal8-hiz0_0003` ve `kanal32-hiz0_0003` sıfırdan beşer epoch tamamladı; seed 42, batch boyutu 64, Adam, veri ayrımları ve augmentation sabit tutuldu.
- Mevcut üç aday yeniden eğitilmedi; checkpoint dosyaları bayt düzeyinde, geçmişleri de içerik olarak aynı kaldı.
- Küçük yeni adayın en iyi sonucu üçüncü epoch’ta: validation kaybı 0.404112, accuracy %81,30. Bu bütçede eski küçük adayın 0.380343 kaybını iyileştirmedi.
- Geniş yeni adayın en iyi sonucu beşinci epoch’ta: validation kaybı 0.340361, accuracy %85,28. Parametre sayısı 111.681; önceki öndeki adayın 32.801 parametresinden daha büyük.
- Geniş adayda precision %91,69, recall %77,55, specificity %92,99, F1 0.8403, ROC-AUC 0.9361, PR-AUC 0.9392 ve AP 0.9392 bulundu.
- Geniş adayın confusion matrix sayıları: TN=15.249, FP=1.150, FN=3.675, TP=12.694. Önceki 16 kanallı liderden daha az yanlış pozitif, daha fazla kaçırılan pozitif üretti; karar eşiği hâlâ 0,5.
- Beş adayın sıralaması, metrik tablosu, confusion matrix, ROC/PR, öndeki adayın hata örnekleri ve kayıp eğrileri notebookta güncellendi. Tüm 12 kod hücresi yaklaşık 1.356 saniyede başarıyla çalıştı.
- Test verisi kullanılmadı; nihai model veya karar eşiği seçilmedi.
- Önerilen sonraki aşama: 16 ve 32 kanallı öndeki iki adayı aynı beş epoch bütçesinde ek bir bağımsız seed ile karşılaştırmak; ardından seçim amacına göre eşik dengelerini değerlendirmek. Bu öneri daha sonra aşağıdaki seed 43 aşamasında uygulandı.

## 1 Ocak 2027 — Seed 43 tekrarları

Bu aşama tamamlandı; `6f94adb` sonrasındaki validation taraması commit’i kapsamındadır.

- `kanal16-hiz0_0003-tohum43` ve `kanal32-hiz0_0003-tohum43` sıfırdan beşer epoch tamamladı. Seed 43; batch boyutu 64, öğrenme hızı 0,0003, Adam, augmentation ve resmî veri ayrımları sabit kaldı.
- Mevcut beş aday yeniden eğitilmedi; on checkpoint dosyası bayt düzeyinde, beş geçmiş kaydı içerik olarak korundu.
- 16 kanallı yeni adayın en iyi checkpoint’i dördüncü epoch’ta: kayıp **0,413757**, accuracy **%80,35**, recall **%69,30**, ROC-AUC **0,9136**. Beşinci epoch accuracy değerinin yüksek olması kayba göre seçimi değiştirmedi.
- 32 kanallı yeni adayın en iyi checkpoint’i beşinci epoch’ta: kayıp **0,387312**, accuracy **%83,47**, recall **%72,41**, ROC-AUC **0,9293**. Precision **%92,94**; TN=15.498, FP=901, FN=4.516, TP=11.853.
- Seed 42/43 için kayıp ortalaması ± örneklem standart sapması: 16 kanal **0,3848 ± 0,0409**, 32 kanal **0,3638 ± 0,0332**. Ortalama accuracy sırasıyla **%82,28/%84,37**, ortalama recall **%74,15/%74,98**.
- 32 kanal iki seed’de de daha düşük kayıpla önde. En iyi tek checkpoint hâlâ `kanal32-hiz0_0003` (seed 42); model seçimi geçici.
- Notebooka iki seed özeti eklendi; `seed_comparison.json` yerel ağırlık klasörüne kaydedildi. Confusion matrix ve kayıp grafiklerinde yedi aday 2×4 düzende gösteriliyor. Geçici ilerleme çubukları temizlendi; epoch sonuçları korundu.
- Notebookun 13 kod hücresi yaklaşık **1.480 saniyede** hatasız çalıştı. Tüm adayların hedefi toplam beş epoch; tamamlanan deneyi yeniden çalıştırmak epoch eklemiyor.
- İki tekrar aynı validation kümesindedir; istatistiksel üstünlük veya genel en iyi model iddiası taşımaz. Yeni veri/dependency indirilmedi; test verisi kullanılmadı; eşik 0,5 kaldı.
- Önerilen sonraki aşama: iki 32 kanallı çalıştırmada validation karar eşiklerini karşılaştırarak precision/recall ve yanlış negatif/pozitif dengesini görmek. Bu öneri aşağıdaki eşik karşılaştırması aşamasında uygulandı; nihai eşik seçilmedi.

## 1 Ocak 2027 — Validation karar eşikleri

Bu aşama tamamlandı; aşağıdaki validation taraması commit’i kapsamındadır. Ağırlıklar ve çalışma JSON dosyaları yereldedir.

- `binary_metrics` artık isteğe bağlı olasılık eşiği alıyor; varsayılan 0,5 korunuyor. Eşik logite çevrilerek ham skorlarla karşılaştırılıyor; eşiğe eşit skor pozitif sayılıyor.
- Notebooka tek bir eşik karşılaştırma kod hücresi eklendi. 32 kanallı seed 42/43 modellerinin en iyi checkpoint’leri için 0,3 / 0,4 / 0,5 karşılaştırıldı; altı satırlık tablo ve yerel `threshold_comparison.json` oluşturuldu.
- Seed 42’de 0,5 → 0,3: recall **%77,55 → %86,36**, precision **%91,69 → %85,52**, FN **3.675 → 2.232**, FP **1.150 → 2.393**.
- Seed 43’te 0,5 → 0,3: recall **%72,41 → %80,97**, precision **%92,94 → %88,70**, FN **4.516 → 3.115**, FP **901 → 1.689**.
- Denenen eşiklerde F1 iki seed’de de 0,3’te en yüksek. Accuracy seed 42’de 0,4, seed 43’te 0,3’te en yüksek; nihai veya global en iyi eşik seçilmedi.
- Kayıp, ROC-AUC, PR-AUC ve AP sabit kaldı. Mevcut model karşılaştırma metriklerinin varsayılan eşiği 0,5.
- Beş değerlendirme testi geçti; olasılık/logit eşik dönüşümü, sınır eşitliği ve eşikten bağımsız metrikler doğrulandı. Temiz kernel ile 14 kod hücresi yaklaşık **59 saniyede** hatasız çalıştı.
- Hiçbir deney yeniden eğitilmedi; yedi eğitim geçmişi ve 14 checkpoint dosyası korundu. Veri/dependency indirilmedi, test kümesi kullanılmadı.
- Önerilen sonraki aşama: 32 kanallı CNN’de yalnızca `weight_decay=0.0001` değişikliğini aynı beş epoch ve seed 42/43 ile denemek. Öğrenme hızı 0,0003 ve değerlendirme eşiği 0,5 kalacak. Bu öneri aşağıdaki weight decay aşamasında uygulandı ve tamamlandı.

## 1 Ocak 2027 — Weight decay deneyi

Bu aşama tamamlandı; aşağıdaki validation taraması commit’i kapsamındadır. Ağırlıklar ve çalışma JSON dosyaları yereldedir.

- `run_experiments`, Adam için isteğe bağlı `weight_decay` ayarını kullanıyor; belirtilmeyen eski deneylerde değer 0 kalır. `ceza0_0001` adları 0,0001 değerini gösterir.
- `kanal32-hiz0_0003-ceza0_0001` ve `kanal32-hiz0_0003-ceza0_0001-tohum43` sıfırdan tam veride beşer epoch tamamladı. Seed 42/43, öğrenme hızı 0,0003, batch boyutu 64, modelin 111.681 parametresi ve veri hazırlama sabit kaldı.
- Seed 42’de kayıp **0,340361 → 0,318141**, accuracy **%85,28 → %86,63**, recall **%77,55 → %81,04**; en iyi epoch 5.
- Seed 43’te kayıp **0,387312 → 0,371705**, accuracy **%83,47 → %83,98**, recall **%72,41 → %73,96**; en iyi epoch 5.
- İki-seed ortalama kaybı **0,3638 → 0,3449**, ortalama accuracy **%84,37 → %85,30**, ortalama recall **%74,98 → %77,50**. Kayıp örneklem standart sapması 0,0332 → 0,0379; iki tekrar istatistiksel üstünlük veya yakınsama iddiası için yeterli değildir.
- İki seed’de F1 ve ROC-AUC iyileşti; precision/specificity biraz azaldı. Seed 42’de FN 3.675 → 3.104, FP 1.150 → 1.276; seed 43’te FN 4.516 → 4.262, FP 901 → 989.
- Yeni geçici lider `kanal32-hiz0_0003-ceza0_0001`: precision **%91,22**, F1 **0,8583**, ROC-AUC **0,9430**, PR-AUC/AP **0,9447**, TN=15.123, FP=1.276, FN=3.104, TP=13.265. Eşik 0,5; nihai model/eşik seçilmedi.
- Önceki yedi aday yeniden eğitilmedi; yedi geçmiş ve 14 checkpoint dosyası korundu. Önceki seed özeti ve eşik tablosu aynı `weight_decay=0` kayıtlarını gösteriyor. Yeni dört satırlık tablo `decay_comparison.json` olarak yerelde kaydedildi.
- Notebookun **15 kod hücresi** yaklaşık **1.552 saniyede** hatasız tamamlandı; dokuz adayın metrikleri ve 3×3 grafikleri güncellendi. Geçici ilerleme çubukları temizlendi; epoch sonuçları korundu.
- Dört deney testi geçti; weight decay’in ağırlıkları etkilediği, optimizer kaydında korunduğu, devam eğitimine taşındığı ve aynı deneyde değiştirilmesinin reddedildiği doğrulandı.
- Raporlanan kayıplar BCE’dir; weight decay Adam güncellemesinde uygulanır. Dependency veya haricî içerik eklenmedi; test kümesi kullanılmadı.
- Önerilen sonraki aşama: bu CNN’i referans alıp küçük bir önceden eğitilmiş modelle transfer learning karşılaştırması yapmak. Bu aşama henüz uygulanmadı veya çalıştırılmadı; test son değerlendirmeye ayrılmış kalacak.

## 1 Ocak 2027 — İki aşamalı hız ve ceza taraması

Bu aşama tamamlandı; aşağıdaki validation taraması commit’i kapsamındadır. Ağırlıklar ve çalışma JSON dosyaları yereldedir.

- Sekiz yeni bağımsız çalıştırma beşer epoch tamamladı; toplam **40 yeni epoch**. Seed 42/43, 32 temel kanal, 111.681 parametre, Adam, batch 64, augmentation, resmî train/validation ayrımları ve değerlendirme eşiği 0,5 sabit tutuldu.
- İlk aşama, ceza 0,0001 sabitken hızları karşılaştırdı. İki-seed ortalama validation kayıpları: hız **0,0001 → 0,396955**, **0,0003 → 0,344923**, **0,001 → 0,335911**. Seçilen hız **0,001**.
- İkinci aşama seçilen hızda cezaları karşılaştırdı: ceza **0,00001 → 0,365652**, **0,0001 → 0,335911**, **0,001 → 0,376416**. Seçilen ceza **0,0001**; azaltmak veya artırmak bu bütçede iyileştirmedi.
- Geçici ayar: **32 kanal / hız 0,001 / ceza 0,0001**. Ortalama kayıp 0,344923 → 0,335911, ortalama accuracy %85,30 → %85,46. Kayıp örneklem standart sapması 0,024227; yalnızca iki seed var.
- Seed 42’de önceki hız 0,0003 çok az daha düşük kayıplı (0,318141 ve 0,318780); seed 43’te yeni hız 0,001 daha iyi (0,353042 ve 0,371705). Tekil kayıp sıralaması ve ortalamaya dayalı ayar seçimi ayrı gösteriliyor.
- Hata görsellerinde seçilen ayarın sabit seed 42 temsilcisi kullanılıyor: accuracy **%86,72**, precision **%93,96**, recall **%78,47**, F1 **0,8552**, ROC-AUC **0,9473**; TN=15.573, FP=826, FN=3.525, TP=12.844. En iyi seed ayrıca seçilmedi.
- Aynı ayarın seed 43 checkpoint’i ikinci epoch’ta: kayıp **0,353042**, accuracy **%84,19**, recall **%77,38**. Her çalıştırmada son epoch yerine kendi en düşük kayıplı checkpoint’i kullanıldı.
- `create_experiments` parametre/değer adlarını ve seed ayrımını oluşturuyor. `compare_settings` tam seed çiftlerini, eşit epoch/batch bütçesini doğrulayıp ortalama kayıpla sıralıyor; örneklem standart sapması ve ortalama accuracy de kaydediliyor.
- Altı deney testi geçti; ortalamaya göre seçim, üretilen adlar, eksik/uyumsuz karşılaştırma reddi ve önceki eğitim/optimizer davranışları doğrulandı.
- İki aşama notebookta görünür ve sıralı; ceza aşamasının hızı ilk sonuçtan alınır. Tekrar çalıştırmak yinelenen kayıt veya tamamlanan adaylara ek epoch oluşturmaz. Aşama JSON özetleri yerel ağırlık klasöründe.
- İlk çalışma **18 kod hücresini 6.059 saniyede** (yaklaşık 101 dakika) tamamladı. Son sunum/temsilci seçimi değişikliklerinin ardından temiz-kernel doğrulaması **150 saniyede**, yeniden eğitim yapmadan hatasız tamamlandı.
- Önceki dokuz adayın **18 checkpoint dosyası ve dokuz geçmiş kaydı** korundu. Eski iki-seed, eşik ve ilk ceza tabloları aynı tarihsel kayıtları gösteriyor ve değişmedi. Toplam 17 adayın metrikleri/grafikleri güncellendi; kayıp çizimi son kod hücresinde kaldı.
- Test verisi kullanılmadı; veri/dependency/haricî içerik indirilmedi. Tüm hız/ceza birleşimleri denenmedi, yalnızca iki-seed ve beş-epoch bütçesinde sıralı arama yapıldı; nihai model/eşik seçilmedi.
- Önerilen sonraki aşama: ceza 0,0001 sabitken öndeki hız 0,0003 ve 0,001’i seed 44 ile doğrulamak. Ortalama fark küçük ve seed sıralamaları farklı. Bu ek doğrulama henüz yapılmadı; ardından transfer learning karşılaştırması planlanıyor.

## 2 Ocak 2027 — Git kaydı

Bu kaydı içeren commit mesajı: **`feat: expand CNN validation and hyperparameter search`**.

- `6f94adb` sonrasındaki bütünleşik kapsam: ek CNN genişlikleri, seed 43 tekrarları, değiştirilebilir karar eşiği, weight decay desteği, iki-seed ortalamasıyla sıralı hız/ceza taraması, çalıştırılmış notebook ve güncel grafikler.
- Commit öncesi bütün regresyon paketi çalıştırıldı: **16 test geçti**. Notebook şeması, 18 tamamlanmış kod hücresi, yorum/docstring yasağı, üç yetkili notebook, dosya boyutları ve secret taraması doğrulandı.
- Veri, ağırlıklar, yerel deney JSON dosyaları, `.venv/`, özel `docs/` ve `ornek.ipynb` Git dışında tutuldu. MIT kod lisansı ve ayrı CC0 veri lisansı değişmedi.
- Çalışılan dal `main`; kullanıcı bu kapsamın commit ve push işlemini açıkça istedi. Sürüm, tag, PR veya Release hazırlanmıyor. Nihai model/eşik seçimi ve test-kümesi değerlendirmesi yapılmadı.
- Sonraki öneri: ceza 0,0001 ile öndeki hız 0,0003 ve 0,001’i seed 44’te doğrulamak; küçük ortalama farkın ardından transfer learning karşılaştırmasına geçmek.

## Sınırlamalar ve tamamlanmayan işler

- Üç CNN genişliği denendi. Son aşamalarda 32 kanallı modelde hız 0,0001 / 0,0003 / 0,001 ve farklı hızlarda ceza 0 / 0,00001 / 0,0001 / 0,001 kayıtları oluştu; bütün birleşimler denenmedi. Toplam 17 çalıştırma, en fazla iki seed ve beş epoch bütçesi var; genel olarak en iyi model bulunduğu iddia edilmiyor.
- Validation recall, precision, specificity, F1, ROC-AUC, PR-AUC, AP ve confusion matrix artık hesaplanıyor. Yanlış örnek görselleri eklendi; iki seed değerlendirmesi tamamlandı, ancak sistematik doku/lam düzeyinde hata incelemesi ve daha kapsamlı tekrarlar tamamlanmadı.
- 32 kanallı adaylarda 0,3 / 0,4 / 0,5 eşikleri incelendi; nihai eşik seçilmedi. Varsayılan model karşılaştırma metriklerinde logit 0, yani olasılık 0,5 eşiği korunuyor.
- Checkpoint’ten devam etme epoch sınırında çalışıyor; yarıda kalan batch konumu kaydedilmiyor. Farklı donanım/yazılımda bit düzeyinde aynı sonuç garanti edilmiyor.
- `num_workers=0` korunmalı; mevcut HDF5 tutamaçlarıyla paralel worker desteği doğrulanmadı.
- Weight decay deney ayarına bağlandı ve 0/0,0001 karşılaştırıldı. Dropout, öğrenme hızı zamanlayıcısı ve otomatik early stopping henüz deney ayarlarına bağlanmadı. Transfer learning ve tek görüntü tahmin aracı da tamamlanmadı.
- Test dosyalarının bütünlüğü denetlendi; model seçimi veya modelin son performans değerlendirmesi için test kümesi kullanılmadı.

## Sonraki hedefler

1. Ceza 0,0001 ile öndeki hız 0,0003 ve 0,001’i seed 44’te karşılaştırarak küçük ortalama farkın kararlılığını incelemek.
2. Referans CNN’i küçük bir önceden eğitilmiş modelle transfer learning yaklaşımı üzerinden karşılaştırmak.
3. Mimari/hiperparametre kararlarından sonra karar eşiğinin precision/recall dengesini belirlenen amaçla değerlendirmek.
4. Mimari, ön işleme, hiperparametreler ve karar eşiğini sabitledikten sonra test kümesinde son değerlendirmeyi yapmak.
5. Sonraki bağımsız geliştirmeleri kullanıcı incelemesine sunmak; yeni commit, push ve beta yayınlarını ayrı açık talimatla yapmak. Her commit mesajını bir önceki committen olan genel farkı kapsayacak şekilde seçmek. Sürüm yayımlandığında gerçek tag ve commitleri bu dosyaya eklemek.

## Lisans ve yerel dosyalar

Özgün kod MIT; PCam verisi resmî kaynakta CC0 olarak belirtiliyor. Kaynak ve lisans ayrıntıları [README.md](README.md) ve [data/README.md](data/README.md) içinde.

Veri, model ağırlıkları, `.venv/`, özel `docs/` klasörü ve `ornek.ipynb` Git dışında. Günlüğe özel doküman içerikleri, veri örnekleri veya ağırlık dosyaları kopyalanmadı.
