# İlerleme Kaydı

Son güncelleme: **1 Ocak 2027**

## Sürüm ve geliştirme durumu

- Yayımlanmış bir sürüm veya tag yok; proje kararlı sürüm değildir.
- İlk planlanan sürüm kilometre taşı `v0.1.0-beta.1`. Aşağıdaki yerel geliştirmeler henüz bir sürüm olarak yayımlanmadı.
- Çalışılan dal: `main`.
- Mevcut aşama: aday CNN modellerini ve hiperparametreleri train/validation ayrımlarını koruyarak karşılaştırma.
- Güncel geçici aday: `kanal16-hiz0_0003`, en iyi validation kaybı üçüncü epoch’ta **0.355901**, accuracy **%84,20**.
- Bu bir görüntü parçası sınıflandırma projesidir; eğitim ve araştırma amaçlıdır, hasta tanısı veya klinik kullanım için uygunluk iddiası taşımaz.

## Gerçek commitler ve GitHub durumu

| Commit | Git kayıt tarihi | Mesaj |
| --- | --- | --- |
| a6d319b | 2026-12-11 | fix: make PCam downloads resumable and verify splits |
| bc98b8d | 2026-12-30 | docs: prepare project snapshot for private GitHub repository |
| 009358e | 2026-12-31 | feat: add preprocessing, training and validation workflows |

Repo: [pcam-metastasis-classifier](https://github.com/barisakk00/pcam-metastasis-classifier). İlk push private olarak yapıldı.

İlk veri hazırlığı ve başlangıç dosyaları önceki commitlerde, ön işleme/eğitim/validation akışı `009358e` commit’inde kayıtlıdır. 1 Ocak 2027 tarihinde eklenen ayrıntılı validation metrikleri, hata analizi, yeni bağımlılık ve ilgili test/dokümantasyon değişiklikleri, bu kaydı içeren `feat: add validation metrics and error analysis` commit’i kapsamında kaydedilir. Sürüm veya tag yayını yapılmadı.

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

Bu bölüm `feat: add validation metrics and error analysis` mesajlı commit’in kapsamını kaydeder; gerçek commit kimliği Git geçmişinden görülebilir.

- `evaluation.py` ve `test_evaluation.py` eklendi; `scikit-learn==1.10.0` bağımlılığı sabitlendi.
- Üç adayın `best.pt` dosyaları validation kümesinin tamamında, 0,5 eşiğiyle değerlendirildi. Eğitim yapılmadı; checkpoint baytları ve beş epoch’luk geçmişler değişmedi.
- Precision, recall, specificity, F1, ROC-AUC, trapez PR-AUC, AP ve TN/FP/FN/TP sayıları hesaplandı. AP ile PR-AUC ayrı tanımlandı.
- Notebooka metrik tablosu, confusion matrix, ROC/PR eğrileri ve öndeki adayın dört false negative/dört false positive örneği eklendi. Kayıp eğrisi hücresi sonda korundu; toplam 12 kod hücresi başarıyla çalıştı.
- Öndeki aday `kanal16-hiz0_0003`: precision %88,15, recall %79,00, specificity %89,40, F1 0.833247, ROC-AUC 0.929836, PR-AUC 0.924488, AP 0.924497.
- Bu adayın confusion matrix sayıları: TN=14.660, FP=1.739, FN=3.437, TP=12.932. Küçük adayın recall’ı %81,81; FN=2.977 iken FP=2.542. Bu fark, accuracy’nin tek başına model davranışını özetleyemediğini gösteriyor.
- Son regresyon doğrulamasında toplam 11 test geçti. Testler gerçek PCam test ayrımını kullanmıyor.
- Metrikler yerelde `models/weights/experiments/validation_metrics.json` dosyasına, grafikler `reports/figures/` klasörüne kaydedildi. Örnekler en emin görünen hatalardan seçildi; temsili rastgele örneklem değildir. Skorlar kalibre edilmiş güven değerleri değildir.
- Test kümesi açılmadı; karar eşiği optimize edilmedi ve nihai model seçilmedi. İki yeni kanal/öğrenme hızı adayı henüz eğitilmedi.

## Sınırlamalar ve tamamlanmayan işler

- Yalnızca seed 42 ile, iki CNN genişliği ve iki öğrenme hızı karşılaştırıldı; genel olarak en iyi model bulunduğu iddia edilmiyor.
- Validation recall, precision, specificity, F1, ROC-AUC, PR-AUC, AP ve confusion matrix artık hesaplanıyor. Yanlış örnek görselleri eklendi; sistematik doku/lam düzeyinde hata incelemesi ve farklı seed değerlendirmesi henüz tamamlanmadı.
- Karar eşiği henüz optimize edilmedi; accuracy hesabında logit 0, yani sigmoid olasılığı 0,5 eşiği kullanılıyor.
- Checkpoint’ten devam etme epoch sınırında çalışıyor; yarıda kalan batch konumu kaydedilmiyor. Farklı donanım/yazılımda bit düzeyinde aynı sonuç garanti edilmiyor.
- `num_workers=0` korunmalı; mevcut HDF5 tutamaçlarıyla paralel worker desteği doğrulanmadı.
- Dropout, weight decay, öğrenme hızı zamanlayıcısı ve otomatik early stopping henüz deney ayarlarına bağlanmadı. Transfer learning ve tek görüntü tahmin aracı da tamamlanmadı.
- Test dosyalarının bütünlüğü denetlendi; model seçimi veya modelin son performans değerlendirmesi için test kümesi kullanılmadı.

## Sonraki hedefler

1. Eklenen validation metriklerini ve yanlış sınıflandırılmış örnekleri incelemek; ardından `kanal8-hiz0_0003` ve `kanal32-hiz0_0003` gibi ayrı, eşit bütçeli adaylarla karşılaştırmayı genişletmek.
2. Gerekirse düzenlileştirme gibi tek bir ayarı değiştiren, ayrı adlarla ve eşit bütçelerle yeni deneyler yapmak.
3. Kısa listedeki modelleri farklı seed’lerle tekrar ederek sonuç kararlılığını değerlendirmek.
4. Mimari, ön işleme, hiperparametreler ve karar eşiğini sabitledikten sonra test kümesinde son değerlendirmeyi yapmak.
5. Sonraki bağımsız geliştirmeleri kullanıcı incelemesine sunmak; yeni commit, push ve beta yayınlarını ayrı açık talimatla yapmak. Her commit mesajını bir önceki committen olan genel farkı kapsayacak şekilde seçmek. Sürüm yayımlandığında gerçek tag ve commitleri bu dosyaya eklemek.

## Lisans ve yerel dosyalar

Özgün kod MIT; PCam verisi resmî kaynakta CC0 olarak belirtiliyor. Kaynak ve lisans ayrıntıları [README.md](README.md) ve [data/README.md](data/README.md) içinde.

Veri, model ağırlıkları, `.venv/`, özel `docs/` klasörü ve `ornek.ipynb` Git dışında. Günlüğe özel doküman içerikleri, veri örnekleri veya ağırlık dosyaları kopyalanmadı.
