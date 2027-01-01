# PCam Metastasis Classifier
[English](#english) | [Türkçe](#türkçe)

## English

### Purpose

A learning project for classifying metastatic tissue in lymph node histopathology
patches with PCam and Python/PyTorch.
For education and research only; not suitable for clinical use or patient diagnosis.
The prediction unit is an image patch, not a patient.

### Dataset and sources

PCam contains 327,680 RGB patches of 96 × 96 pixels. A positive label indicates
at least one tumor pixel in the central 32 × 32 region. Official split sizes:
262,144 train, 32,768 validation (`valid`), 32,768 test. Local verification
confirmed these counts and preserved the original splits without source-slide overlap. Validation is for model/parameter selection; test is only for final evaluation.

[PCam](https://github.com/basveeling/pcam),
[Zenodo](https://zenodo.org/records/2546921),
[Veeling et al. (2018), Rotation Equivariant CNNs for Digital Pathology](https://arxiv.org/abs/1806.03962),
[Ehteshami Bejnordi et al. (2017), Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer](https://doi.org/10.1001/jama.2017.14585).

Keep files under `data/raw/train/`, `data/raw/validation/` and `data/raw/test/`, outside Git. Official filenames are preserved; the `valid` split uses the `validation/` folder. See [local data notes](data/README.md).
All nine image, label and metadata files total about 8.05 GB to download;
budget about 20 GB free for archives, extraction and working room.
Completeness was rechecked on 2026-12-31. Missing label files were restored; all publisher checksums, gzip CRCs and extracted-content comparisons passed. The 15 local files occupy 17,107,444,071 bytes (about 17.11 GB), including retained archives.

### Setup and notebooks

The project uses Python 3.14.0 in a local `.venv`. The compact `download_check.ipynb` notebook calls
download and verification helpers from `src/pcam_classifier/download.py`.
The download cell handles all official splits in separate folders, reuses verified files and completed range-validated chunks. No model weights are downloaded.
`requirements.txt` pins direct dependencies; it is not a complete transitive lock.
GPU setup was previously verified on Windows with PyTorch `2.11.0+cu128`, CUDA 12.8 and an NVIDIA RTX 5060 Laptop GPU. The download notebook has five short code cells for dataset preparation, verification and a training-image preview. The exploration notebook independently reads the prepared training data and shows class counts, a distribution chart and four sample images per class; the workflow now includes PyTorch data loading, and all seven code cells were executed successfully.
The commands below reproduce the verified GPU setup. For other hardware,
choose the appropriate build with the
[official PyTorch installer](https://pytorch.org/get-started/locally/).
From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name pcam-metastasis-classifier --display-name "PCam Metastasis Classifier"
.\.venv\Scripts\python.exe -m jupyterlab
```

The first command is needed only if `.venv` does not exist. If `python` opens the
Windows Store alias, use the full path to the installed interpreter.
The notebook does not install packages automatically.
Run `notebooks/download_check.ipynb` with the project kernel to prepare or recheck the dataset.
Continue in `notebooks/preprocess.ipynb`; it reads the local training files without downloading them or requiring variables from the other notebook.
Run `notebooks/validation.ipynb` for model/hyperparameter selection. Candidates learn only from the official train split and are ranked by validation loss. The initial candidates are a CNN with channels 16/32/64 at learning rates 0.001 and 0.0003, plus a smaller CNN with channels 8/16/32 at learning rate 0.001. All use Adam, BCEWithLogitsLoss, batch size 64, seed 42 and the same initial one-epoch budget. Each starts from scratch; the historical baseline checkpoint is preserved separately.

`epoch_budget` is the total target per candidate. Re-running skips completed candidates; increasing the budget adds only missing epochs. Each candidate keeps `config.json`, `best.pt`, `best_last.pt` and `best_history.json` under `models/weights/experiments/<name>/`. Changing model or hyperparameters requires a new experiment name. The ranked summary is `models/weights/experiments/comparison.json`. Checkpoints resume at completed epoch boundaries, including optimizer and random states. Use the current `num_workers=0` workflow; exact cross-hardware reproducibility is not guaranteed.
Start Jupyter in the root or `notebooks/`.
In `validation.ipynb`, imports come first, shared settings and the `experiments` list are in one cell, and `configs` is built immediately before `run_experiments`. Run cells from the top in the same kernel; after restarting the kernel, use Run All. The revised six-cell notebook was verified without adding epochs or changing checkpoint weights.
The final cell of `validation.ipynb` reads each candidate's complete saved history, plots train and validation loss against epoch, and marks the lowest-validation-loss epoch. It also writes `reports/figures/validation_learning_curves.png`. To redraw the curves without training, run the imports/settings cells and then this final plotting cell.

The settings cell displays `(device, epoch_budget)`. Each experiment reports its saved/target epoch counts and whether it will train additional epochs or reuse completed results. Changing the target requires re-running the settings cell; after helper-code changes, restart the kernel and run from the top.
After changing `src/` files, restart the kernel and run the cells from the top.
Run the import cell before the download cell.

### Verified local dataset

All nine publisher MD5 checks passed. Every image record was read as uint8 RGB
with shape 96 × 96 × 3. Label counts and metadata rows matched; source-slide
intersections were empty. No temporary download or extraction files remain.

| Split | Images | Negative | Positive | Source slides |
| --- | ---: | ---: | ---: | ---: |
| train | 262,144 | 131,072 | 131,072 | 216 |
| validation | 32,768 | 16,399 | 16,369 | 54 |
| test | 32,768 | 16,391 | 16,377 | 129 |

### Workflow and current model

Completed: all official downloads, publisher checksum verification, gzip extraction,
full image readability, binary-label and metadata-count checks, and source-slide separation.
Download, retry and detailed verification logic stays in `src/pcam_classifier/download.py`.
`download_check.ipynb` preserves the download, verification summary and initial image preview. `preprocess.ipynb` continues exploration: 131,072 negative and 131,072 positive training labels, a class distribution chart and four examples per class selected with random seed 42. HDF5 images are read individually from the `x` array rather than loaded into memory together. Change the seed to view other examples. Validation and test are not used for exploration.
A baseline CNN is implemented in `src/pcam_classifier/model.py`: three convolution/ReLU/pooling blocks and one logit per patch. `src/pcam_classifier/training.py` provides training, validation and best-validation-loss checkpoint saving. The historical baseline run used `BCEWithLogitsLoss`, Adam with learning rate 0.001, batch size 64, seed 42 and one initial full-data epoch. Test data is not loaded. The first full-data epoch completed on 2026-12-31 using the NVIDIA RTX 5060 Laptop GPU. The original six-cell training notebook executed successfully; total notebook execution took about 132 seconds. The checkpoint is `models/weights/baseline_cnn.pt`; loading its weights was verified.

| Initial run, epoch 1 | Loss | Accuracy |
| --- | ---: | ---: |
| Train (262,144 images) | 0.405969 | 81.93% |
| Validation (32,768 images) | 0.415234 | 81.88% |

Training accuracy is averaged over augmented batches while weights change; validation uses the model at the end of the epoch. This is one preliminary epoch, not a final test evaluation or evidence of clinical suitability.
`src/pcam_classifier/dataset.py` now provides `PCamDataset`: images are read on demand, converted from HWC to CHW and scaled to float32 in [0, 1]. Labels are float32. Only training uses random quarter-turns and horizontal flips. Training batches are shuffled with a seeded generator; validation batches keep their original order. Both loaders use batch size 64 and `num_workers=0` for the Windows notebook; keep this setting with the current cached HDF5 file handles.

The executed training batch had shape `(64, 3, 96, 96)` and labels `(64,)`. Pixel conversion, legal augmentations, validation protection, batch order, final partial batches and seeded repeatability were checked locally. No new dependencies were needed.
The checkpoint and experiment workflow passed eight regression tests: resumed training, best-model protection, interrupted saves, independent experiment files, equal budgets, budget extension and reusing completed trials. A short CUDA resumption check also passed. The historical weights-only baseline cannot restore its original optimizer; the new independent experiments save complete training states from their first epoch.

Run the regression tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
All candidates now share a five-epoch budget. The next step is reviewing the saved learning curves and assessing shortlisted candidates with additional validation metrics and repeated seeds. The choice remains provisional; test data stays reserved for final evaluation.

### Initial validation comparison

All three candidates were trained from scratch for one full epoch on 262,144 train images and evaluated on 32,768 validation images. Batch size 64 and seed 42 were shared. The initial seven-cell validation notebook executed successfully in about 354 seconds. Ranking uses validation loss.

| Candidate | Channels | Learning rate | Validation loss | Validation accuracy |
| --- | --- | ---: | ---: | ---: |
| kanal16-hiz0_001 | 16/32/64 | 0.001 | 0.402880 | 82.44% |
| kanal16-hiz0_0003 | 16/32/64 | 0.0003 | 0.433786 | 80.80% |
| kanal8-hiz0_001 | 8/16/32 | 0.001 | 0.440958 | 80.02% |

The provisional candidate is `kanal16-hiz0_001`; its weights are in `models/weights/experiments/kanal16-hiz0_001/best.pt`. One epoch does not establish convergence or a final model choice. Lower learning rates may need more epochs. Test data was not used. Re-running the completed experiment budget was verified to preserve checkpoint files and add no epochs.

### Five-epoch validation comparison

All three candidates continued from epoch 3 to epoch 5 with their existing optimizer and random states; seed 42, batch size 64, model widths and learning rates were unchanged. The original first three history records were preserved. The full seven-cell notebook, including its final learning-curve cell, executed successfully in about 772 seconds. No test data was used.

| Candidate | Best epoch | Best validation loss | Accuracy at best epoch | Epoch 5 validation loss |
| --- | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 3 | 0.355901 | 84.20% | 0.361294 |
| kanal16-hiz0_001 | 2 | 0.377769 | 83.76% | 0.386645 |
| kanal8-hiz0_001 | 3 | 0.380343 | 83.16% | 0.437573 |

The extra epochs did not improve any candidate's best validation loss. The provisional choice remains `kanal16-hiz0_0003` at epoch 3. At epoch 5 its accuracy was 84.28%, but its loss of 0.361294 was worse than epoch 3, so the lower-loss checkpoint was retained. Training loss continued decreasing while validation loss fluctuated or rose; this suggests a generalization gap and does not justify a final model choice from accuracy alone. Review validation recall/F1/ROC-AUC and errors, and check repeatability before a final test evaluation.

[Train and validation loss curves in the notebook](notebooks/validation.ipynb)

### Detailed validation metrics

All three best-validation-loss checkpoints were evaluated on all 32,768 validation images with threshold 0.5 (logit 0). No weights or epoch counts changed. `evaluation.py` computes the metrics with `scikit-learn==1.10.0` (BSD-3-Clause); original project code remains MIT. The expanded 12-cell validation notebook executed successfully in about 30 seconds.

| Candidate | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 0.8815 | 0.7900 | 0.8940 | 0.8332 | 0.9298 | 0.9245 | 0.9245 |
| kanal16-hiz0_001 | 0.8733 | 0.7895 | 0.8857 | 0.8293 | 0.9189 | 0.9174 | 0.9174 |
| kanal8-hiz0_001 | 0.8405 | 0.8181 | 0.8450 | 0.8291 | 0.9162 | 0.9104 | 0.9104 |

PR-AUC is the trapezoidal area under the precision-recall curve. AP is average precision and uses recall-weighted precision without trapezoidal interpolation; they are recorded separately ([scikit-learn definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)). Ranking still uses validation loss. The leading model had TN=14,660, FP=1,739, FN=3,437 and TP=12,932. The smaller model missed fewer positives (FN=2,977) but produced more false positives (FP=2,542) at the same threshold. No new threshold or final model was selected.

The notebook includes confusion matrices, ROC/PR curves and four high-confidence false negatives/false positives from the leading model. These deliberately selected errors are not representative random samples, and probabilities are rounded and uncalibrated. Learning curves remain in the final cell. Metrics are saved locally in the ignored `models/weights/experiments/validation_metrics.json`; generated plots go to `reports/figures/`. Test data was not opened.

All 11 regression tests passed, including known metric values, score ties, no-positive predictions, sample order, partial batches and loading `best.pt` instead of the later checkpoint. This stage is recorded with the commit `feat: add validation metrics and error analysis`. The two proposed new channel/learning-rate candidates have not been trained yet.

### Structure and project status

- `AGENTS.md`: project development instructions.
- `src/pcam_classifier/`: dataset metadata, download/extraction helpers, the PyTorch dataset reader, configurable CNN, training loop, independent experiments and validation metrics.
- `notebooks/download_check.ipynb`: existing dataset preparation and integrity checks.
- `notebooks/preprocess.ipynb`: preserved exploration and PyTorch data-loading preparation.
- `notebooks/validation.ipynb`: candidate training on train data, validation comparison and provisional model/hyperparameter selection.
- `data/`: local-data notes; `raw/` is ignored.
- [ILERLEME.md](ILERLEME.md): Turkish development log with completed stages, verified results, actual commits, development/release status, limitations and next goals.

Add `data/processed/` when needed. Learning-curve figures are saved under `reports/figures/`. Local CNN weights are stored in the ignored `models/weights/` directory.
Data, weights and `.venv/` stay out of Git.
No version is released. First planned milestone: `v0.1.0-beta.1`.
Stable `v1.0.0` requires explicit user approval.
GitHub repository: [pcam-metastasis-classifier](https://github.com/barisakk00/pcam-metastasis-classifier).

### License

Original project code: [MIT](LICENSE), copyright 2026 Baris AK.
PCam data: CC0 according to the official PCam repository, independently of the code license.
Zenodo's general MIT license metadata differs; see [source and checksum notes](data/README.md).
Dependencies retain their licenses. No pretrained weights are included.

### Developer

Baris AK

Artificial Intelligence and Data Engineering Student

## Türkçe

### Amaç

Lenf düğümü histopatoloji görüntü parçalarında metastatik dokuyu
PCam ve Python/PyTorch kullanarak sınıflandırmayı öğreten bir projedir.
Yalnızca eğitim ve araştırma amaçlıdır; klinik kullanıma veya hasta tanısına uygun değildir.
Tahmin birimi hasta değil, görüntü parçasıdır.

### Veri kümesi ve kaynaklar

PCam, 96 × 96 piksel boyutunda 327.680 RGB görüntü parçası içerir. Pozitif etiket,
merkezdeki 32 × 32 bölgede en az bir tümör pikseli olduğunu belirtir.
Resmî ayrımlar: 262.144 train, 32.768 validation (`valid`), 32.768 test.
Yerel doğrulama bu sayıları teyit etti; resmî ayrımlar korundu ve kaynak
lamlar arasında kesişim bulunmadı.
Model/ayar seçiminde validation, yalnızca son değerlendirmede test kullanılır.

[PCam](https://github.com/basveeling/pcam),
[Zenodo](https://zenodo.org/records/2546921),
[Veeling et al. (2018), Rotation Equivariant CNNs for Digital Pathology](https://arxiv.org/abs/1806.03962),
[Ehteshami Bejnordi et al. (2017), Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer](https://doi.org/10.1001/jama.2017.14585).

Dosyalar Git dışında `data/raw/train/`, `data/raw/validation/` ve `data/raw/test/` altında tutulur. Resmî dosya adları korunur; `valid` ayrımı `validation/` klasörüne yerleştirilir.
[Yerel veri notlarına](data/README.md) bakın.
Dokuz görüntü, etiket ve metadata dosyasının toplam indirmesi yaklaşık 8,05 GB'tır;
arşiv, açılmış veri ve çalışma payı için yaklaşık 20 GB boş alan planlayın.
Verinin tamlığı 31 Aralık 2026 tarihinde yeniden kontrol edildi. Eksik etiket dosyaları tamamlandı; tüm yayıncı checksum, gzip CRC ve açılmış içerik karşılaştırmaları geçti. Arşivlerle birlikte 15 yerel dosya yaklaşık 17,11 GB yer kaplıyor.

### Kurulum ve notebooklar

Proje, yerel `.venv` içinde Python 3.14.0 kullanır. Sade `download_check.ipynb` notebooku, indirme ve
doğrulama için `src/pcam_classifier/download.py` içindeki yardımcıları çağırır. İndirme hücresi tüm resmî ayrımları ayrı klasörlere indirir, doğrulanmış dosyaları ve byte aralığı doğrulanmış tamamlanmış parçaları yeniden kullanır. Model ağırlığı indirilmez.
`requirements.txt` doğrudan bağımlılıkları sabitler; tüm alt bağımlılıkları kapsayan
bir kilit dosyası değildir. GPU kurulumu daha önce Windows üzerinde PyTorch `2.11.0+cu128`, CUDA 12.8 ve NVIDIA RTX 5060 Laptop GPU ile doğrulandı. İndirme notebooku veri hazırlığı, doğrulama ve eğitim görüntülerini gösterme için beş kısa kod hücresi içeriyor. İnceleme notebooku hazırlanmış eğitim dosyalarını bağımsız olarak okuyor; sınıf sayıları, dağılım grafiği ve her sınıftan dört örnek gösteriyor. Akışa PyTorch veri yükleme de eklendi; yedi kod hücresinin tamamı başarıyla çalıştırıldı.
Aşağıdaki komutlar doğrulanan GPU kurulumunu yeniden oluşturur. Farklı donanım
için [resmî PyTorch seçicisinden](https://pytorch.org/get-started/locally/) uygun
derlemeyi seçin. Proje kökünden PowerShell ile:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name pcam-metastasis-classifier --display-name "PCam Metastasis Classifier"
.\.venv\Scripts\python.exe -m jupyterlab
```

İlk komut yalnızca `.venv` yoksa gerekir. `python` Windows Store kısayoluna
gidiyorsa kurulu yorumlayıcının tam yolunu kullanın.
Notebook otomatik paket kurulumu yapmaz.
Veriyi hazırlamak veya yeniden kontrol etmek için `notebooks/download_check.ipynb` dosyasını proje kerneliyle çalıştırın.
`notebooks/preprocess.ipynb` ile devam edin; bu notebook indirme yapmadan ve diğer notebooktaki değişkenlere ihtiyaç duymadan yerel eğitim dosyalarını okur.
Model/hiperparametre seçimi için `notebooks/validation.ipynb` dosyasını çalıştırın. Adaylar yalnızca resmî train ayrımından öğrenir, validation kaybına göre sıralanır. İlk adaylar 16/32/64 kanallı CNN için 0.001 ve 0.0003 öğrenme hızları, ayrıca 8/16/32 kanallı küçük CNN için 0.001 öğrenme hızıdır. Hepsi Adam, BCEWithLogitsLoss, batch boyutu 64, seed 42 ve aynı ilk bir epoch bütçesini kullanır. Her aday sıfırdan başlar; eski başlangıç modeli ayrı korunur.

`epoch_budget`, aday başına toplam hedef epoch sayısıdır. Yeniden çalıştırmak tamamlanan adayları atlar; bütçe artırılırsa yalnızca eksik epoch’lar eklenir. Her aday `models/weights/experiments/<name>/` altında `config.json`, `best.pt`, `best_last.pt` ve `best_history.json` dosyalarını tutar. Model veya hiperparametre değişirse yeni deney adı gerekir. Sıralı özet `models/weights/experiments/comparison.json` dosyasındadır. Checkpoint’ler optimizer ve rastgelelik durumları dahil son tamamlanan epoch’tan devam eder. Mevcut `num_workers=0` akışını kullanın; farklı donanımlar arasında birebir aynı sonuç garanti edilmez.
Jupyter'ı kökten veya `notebooks/` içinden başlatın.
`validation.ipynb` içinde önce importlar, ardından aynı hücrede ortak ayarlar ve `experiments` listesi bulunur; `configs`, `run_experiments` çağrısından hemen önce oluşturulur. Hücreleri aynı kernelde yukarıdan aşağı çalıştırın; kernel yeniden başlatıldıktan sonra Run All kullanın. Düzenlenen altı kod hücreli notebook, epoch eklenmeden ve ağırlıklar değiştirilmeden doğrulandı.
`validation.ipynb` dosyasının son hücresi her adayın kayıtlı geçmişinin tamamını okur, train ve validation kayıplarını epoch’a göre çizer ve en düşük validation kaybına sahip epoch’u işaretler. Ayrıca `reports/figures/validation_learning_curves.png` dosyasını oluşturur. Eğitim yapmadan grafiği yeniden çizmek için import/ayar hücrelerini, ardından bu son grafik hücresini çalıştırın.

Ayar hücresi `(device, epoch_budget)` çıktısını gösterir. Her deney kayıtlı/hedef epoch sayılarını ve ek eğitim mi yapılacağını yoksa tamamlanan sonuçların mı kullanılacağını bildirir. Hedef değişince ayar hücresi de yeniden çalıştırılmalı; yardımcı kod değiştiğinde kernel yeniden başlatılıp hücreler en baştan çalıştırılmalıdır.
`src/` dosyaları değiştiğinde kerneli yeniden başlatıp hücreleri en baştan çalıştırın.
İndirme hücresinden önce kütüphane hücresini çalıştırın.

### Doğrulanmış yerel veri

Dokuz yayıncı MD5 kontrolünün tamamı geçti. Her görüntü uint8 RGB olarak
96 × 96 × 3 boyutunda okundu. Etiket ve metadata sayıları eşleşti; kaynak
lamlar arasında kesişim bulunmadı. Yarım indirme veya arşiv açma dosyası kalmadı.

| Ayrım | Görüntü | Negatif | Pozitif | Kaynak lam |
| --- | ---: | ---: | ---: | ---: |
| train | 262.144 | 131.072 | 131.072 | 216 |
| validation | 32.768 | 16.399 | 16.369 | 54 |
| test | 32.768 | 16.391 | 16.377 | 129 |

### Proje akışı ve mevcut model

Tamamlananlar: tüm resmî indirmeler, yayıncı checksum doğrulaması, gzip açma,
bütün görüntülerin okunabilirliği, ikili etiket ve metadata sayısı kontrolleri,
kaynak lamların ayrım kontrolü.
İndirme, yeniden deneme ve ayrıntılı doğrulama mantığı `src/pcam_classifier/download.py` içinde.
`download_check.ipynb` indirme, doğrulama özeti ve ilk görsel incelemeyi korur. `preprocess.ipynb` incelemeye devam eder: 131.072 negatif ve 131.072 pozitif eğitim etiketi, sınıf dağılımı grafiği ve rastgelelik değeri 42 ile seçilen her sınıftan dört örnek. Görüntüler belleğe topluca yüklenmek yerine HDF5 dosyasının `x` dizisinden tek tek okunur. Başka örnekler için rastgelelik değerini değiştirebilirsin. İnceleme için validation ve test kullanılmaz.
`src/pcam_classifier/model.py` içinde üç evrişim/ReLU/havuzlama bloğu ve görüntü başına tek logit üreten bir başlangıç CNN’i var. `src/pcam_classifier/training.py`, eğitim, validation ve en düşük validation kaybına sahip ağırlıkları kaydetme işlemlerini içerir. Önceki başlangıç denemesi `BCEWithLogitsLoss`, öğrenme hızı 0.001 olan Adam, batch boyutu 64, seed 42 ve tüm veride bir epoch kullandı. Test verisi açılmaz. İlk tam veri epoch’u 31 Aralık 2026 tarihinde NVIDIA RTX 5060 Laptop GPU üzerinde tamamlandı. İlk eğitim notebookunun altı kod hücresi de başarıyla çalıştı; notebookun toplam çalışması yaklaşık 132 saniye sürdü. Ağırlık dosyası `models/weights/baseline_cnn.pt`; ağırlıkların yeniden yüklenmesi doğrulandı.

| İlk deneme, epoch 1 | Kayıp | Accuracy |
| --- | ---: | ---: |
| Train (262.144 görüntü) | 0.405969 | %81,93 |
| Validation (32.768 görüntü) | 0.415234 | %81,88 |

Eğitim accuracy’si ağırlıklar değişirken artırılmış batch’lerde ortalanır; validation epoch sonundaki modelle ölçülür. Bu tek başlangıç epoch’udur; son test değerlendirmesi veya klinik uygunluk kanıtı değildir.
`src/pcam_classifier/dataset.py` artık `PCamDataset` sınıfını içerir: görüntüler gerektiğinde okunur, HWC sırasından CHW sırasına çevrilir ve [0, 1] aralığında float32 olur. Etiketler float32 türündedir. Yalnızca eğitim verisine rastgele 90° katlarında döndürme ve yatay çevirme uygulanır. Eğitim batch’leri sabit başlangıç değerli bir üreteçle karıştırılır; validation sırası korunur. İki yükleyici de Windows notebooku için batch boyutu 64 ve `num_workers=0` kullanır; mevcut önbellekli HDF5 dosya tutamaçlarıyla bu ayar korunmalıdır.

Çalıştırılan eğitim batch’i `(64, 3, 96, 96)`, etiketler `(64,)` boyutundaydı. Piksel dönüşümü, uygun augmentation işlemleri, validation koruması, batch sırası, son eksik boyutlu batch ve sabit başlangıçla tekrarlanabilirlik yerel olarak kontrol edildi. Yeni bağımlılık gerekmedi.
Checkpoint ve deney akışı sekiz regresyon testinden geçti: eğitime devam etme, en iyi modelin korunması, kayıt kesintileri, bağımsız deney dosyaları, eşit bütçe, bütçe artırma ve tamamlanan denemeleri yeniden kullanma. Kısa bir CUDA devam denemesi de geçti. Eski yalnızca ağırlık içeren başlangıç modeli özgün optimizer’ını geri getiremez; yeni bağımsız deneyler ilk epoch’tan itibaren tam eğitim durumunu kaydeder.

Regresyon testleri `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` ile çalıştırılır.
Bütün adaylar artık aynı beş epoch bütçesine ulaştı. Sıradaki adım kayıtlı kayıp eğrilerini inceleyip kısa listedeki adayları ek validation metrikleri ve farklı seed tekrarlarıyla değerlendirmektir. Seçim geçicidir; test verisi son değerlendirmeye ayrılmış kalır.

### İlk validation karşılaştırması

Üç aday da 262.144 train görüntüsünde sıfırdan bir tam epoch eğitildi ve 32.768 validation görüntüsünde değerlendirildi. Batch boyutu 64 ve seed 42 ortaktı. İlk yedi kod hücreli validation notebooku yaklaşık 354 saniyede başarıyla çalıştı. Sıralama validation kaybına göre yapılır.

| Aday | Kanallar | Öğrenme hızı | Validation kaybı | Validation accuracy |
| --- | --- | ---: | ---: | ---: |
| kanal16-hiz0_001 | 16/32/64 | 0.001 | 0.402880 | %82.44 |
| kanal16-hiz0_0003 | 16/32/64 | 0.0003 | 0.433786 | %80.80 |
| kanal8-hiz0_001 | 8/16/32 | 0.001 | 0.440958 | %80.02 |

Geçici aday `kanal16-hiz0_001`; ağırlıkları `models/weights/experiments/kanal16-hiz0_001/best.pt` içinde. Tek epoch yakınsamayı veya nihai model seçimini göstermez. Düşük öğrenme hızları daha fazla epoch gerektirebilir. Test verisi kullanılmadı. Tamamlanmış deney bütçesini yeniden çalıştırmanın checkpoint dosyalarını koruduğu ve epoch eklemediği doğrulandı.

### Beş epoch validation karşılaştırması

Üç aday da mevcut optimizer ve rastgelelik durumlarıyla üçüncü epoch’tan beşinciye devam etti; seed 42, batch boyutu 64, model genişlikleri ve öğrenme hızları aynı kaldı. İlk üç epoch’un özgün geçmiş kayıtları korundu. Son kayıp eğrisi hücresi dahil yedi kod hücreli notebook yaklaşık 772 saniyede başarıyla çalıştı. Test verisi kullanılmadı.

| Aday | En iyi epoch | En iyi validation kaybı | En iyi epoch accuracy | Epoch 5 validation kaybı |
| --- | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 3 | 0.355901 | %84.20 | 0.361294 |
| kanal16-hiz0_001 | 2 | 0.377769 | %83.76 | 0.386645 |
| kanal8-hiz0_001 | 3 | 0.380343 | %83.16 | 0.437573 |

Ek epoch’lar hiçbir adayın en düşük validation kaybını iyileştirmedi. Geçici seçim üçüncü epoch’taki `kanal16-hiz0_0003` olarak kaldı. Bu adayın beşinci epoch accuracy’si %84,28 olsa da 0.361294 kaybı üçüncü epoch’tan kötüydü; düşük kayıplı checkpoint korundu. Eğitim kaybı düşmeye devam ederken validation kaybı dalgalandı veya yükseldi; bu, genelleme farkına işaret eder ve yalnızca accuracy ile nihai seçim yapmayı haklı çıkarmaz. Son test değerlendirmesinden önce validation recall/F1/ROC-AUC ve hata örnekleri incelenmeli, tekrarlanabilirlik kontrol edilmelidir.

[Notebooktaki train ve validation kayıp eğrileri](notebooks/validation.ipynb)

### Ayrıntılı validation metrikleri

Üç adayın en düşük validation kaybına sahip checkpoint’leri, 32.768 validation görüntüsünün tamamında 0,5 eşiğiyle (logit 0) değerlendirildi. Ağırlıklar ve epoch sayıları değişmedi. `evaluation.py`, metrikleri `scikit-learn==1.10.0` (BSD-3-Clause) ile hesaplıyor; özgün proje kodu MIT olarak kaldı. Genişletilen 12 kod hücreli validation notebooku yaklaşık 30 saniyede başarıyla çalıştı.

| Aday | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 0.8815 | 0.7900 | 0.8940 | 0.8332 | 0.9298 | 0.9245 | 0.9245 |
| kanal16-hiz0_001 | 0.8733 | 0.7895 | 0.8857 | 0.8293 | 0.9189 | 0.9174 | 0.9174 |
| kanal8-hiz0_001 | 0.8405 | 0.8181 | 0.8450 | 0.8291 | 0.9162 | 0.9104 | 0.9104 |

PR-AUC, precision-recall eğrisinin trapez alanıdır. AP, trapez interpolasyonu yerine recall artışlarıyla ağırlıklandırılmış precision ortalamasıdır; ayrı kaydedilirler ([scikit-learn tanımı](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)). Sıralama hâlâ validation kaybına göre yapılır. Öndeki modelde TN=14.660, FP=1.739, FN=3.437 ve TP=12.932 bulundu. Küçük model aynı eşikte daha az pozitif kaçırdı (FN=2.977), fakat daha fazla yanlış pozitif üretti (FP=2.542). Yeni eşik veya nihai model seçilmedi.

Notebookta confusion matrix, ROC/PR eğrileri ve öndeki modelin emin göründüğü dört false negative/false positive örneği bulunur. Bilerek seçilen bu hatalar temsili rastgele örneklem değildir; olasılıklar yuvarlatılmıştır ve kalibre edilmemiştir. Kayıp eğrileri son hücrede kalır. Metrikler yerelde Git dışında tutulan `models/weights/experiments/validation_metrics.json` dosyasına, grafikler `reports/figures/` klasörüne kaydedilir. Test verisi açılmadı.

Bilinen metrik değerleri, eşit skorlar, pozitif tahmin bulunmaması, örnek sırası, son kısmi batch ve son checkpoint yerine `best.pt` yükleme dahil 11 regresyon testi geçti. Bu aşama `feat: add validation metrics and error analysis` mesajlı commit kapsamında kaydedilir. Önerilen iki yeni kanal/öğrenme hızı adayı henüz eğitilmedi.

### Yapı ve proje durumu

- `AGENTS.md`: proje geliştirme yönergeleri.
- `src/pcam_classifier/`: veri bilgileri, indirme/arşiv açma yardımcıları, PyTorch veri okuyucusu, ayarlanabilir CNN, eğitim döngüsü, bağımsız deneyler ve validation metrikleri.
- `notebooks/download_check.ipynb`: mevcut veri hazırlığı ve bütünlük kontrolleri.
- `notebooks/preprocess.ipynb`: mevcut inceleme ve PyTorch veri yükleme hazırlığı.
- `notebooks/validation.ipynb`: train üzerinde aday eğitimi, validation karşılaştırması ve geçici model/hiperparametre seçimi.
- `data/`: yerel veri notları; `raw/` Git dışında.
- [ILERLEME.md](ILERLEME.md): tamamlanan aşamaları, doğrulanmış sonuçları, gerçek commitleri, geliştirme/sürüm durumunu, sınırlamaları ve sonraki hedefleri içeren Türkçe geliştirme günlüğü.

`data/processed/` ihtiyaç oluşunca eklenecek. Kayıp eğrileri `reports/figures/` altında kaydedilir. Yerel CNN ağırlıkları Git dışında kalan `models/weights/` klasörüne kaydedilir.
Veriler, ağırlıklar ve `.venv/` Git dışında tutulur.
Henüz sürüm yayımlanmadı. İlk hedef: `v0.1.0-beta.1`.
Kararlı `v1.0.0` için açık kullanıcı onayı gerekir.
GitHub reposu: [pcam-metastasis-classifier](https://github.com/barisakk00/pcam-metastasis-classifier).

### Lisans

Özgün proje kodu: [MIT](LICENSE), telif sahibi 2026 Baris AK.
PCam verisi: resmî PCam reposuna göre CC0; kod lisansından bağımsızdır.
Zenodo'nun genel MIT lisans metadata bilgisi farklıdır; [kaynak ve checksum notlarına](data/README.md) bakın.
Bağımlılıklar kendi lisanslarını korur. Önceden eğitilmiş ağırlık bulunmaz.

### Geliştirici

Baris AK

Yapay Zekâ ve Veri Mühendisliği Öğrencisi
