# PCam Metastasis Classifier
[English](#english) | [Türkçe](#türkçe)

## English

### Purpose

A learning project for classifying metastatic tissue in lymph node histopathology
patches with PCam and, in later stages, Python/PyTorch.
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
All files were downloaded, extracted and verified on 2026-12-11. The 15 local files occupy 17,107,444,071 bytes (about 17.11 GB), including retained archives.

### Setup and notebook

The project uses Python 3.14.0 in a local `.venv`. The compact notebook calls
download and verification helpers from `src/pcam_classifier/download.py`.
The download cell handles all official splits in separate folders, reuses verified files and completed range-validated chunks. No model weights are downloaded.
`requirements.txt` pins direct dependencies; it is not a complete transitive lock.
GPU setup was previously verified on Windows with PyTorch `2.11.0+cu128`, CUDA 12.8 and an NVIDIA RTX 5060 Laptop GPU. The current notebook has four short code cells for dataset preparation and verification; all four were executed successfully.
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
Open `notebooks/pcam_metastasis_classifier.ipynb` with the project kernel.
Start Jupyter in the root or `notebooks/`.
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
The notebook contains only imports, a data path, the download call and the final summary.
No model training, saved checkpoint or model-evaluation metrics exist.
The next development stage is training-data exploration.

### Structure and project status

- `AGENTS.md`: project development instructions.
- `src/pcam_classifier/`: dataset file metadata and reusable download/extraction code.
- `notebooks/pcam_metastasis_classifier.ipynb`: the only notebook, extended step by step.
- `data/`: local-data notes; `raw/` is ignored.
- `ILERLEME.md`: currently empty; future version features will be recorded in Turkish.

Add `data/processed/`, `models/` and `reports/figures/` when needed.
Data, weights and `.venv/` stay out of Git.
No version is released. First planned milestone: `v0.1.0-beta.1`.
Stable `v1.0.0` requires explicit user approval.
GitHub repository: [pcam-metastasis-classifier](https://github.com/barisakk00/pcam-metastasis-classifier) (private).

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

PCam ile lenf düğümü histopatoloji görüntü parçalarında metastatik dokuyu
sınıflandırmayı öğreten bir projedir. Sonraki aşamalarda Python/PyTorch kullanılacak.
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
Tüm dosyalar 11 Aralık 2026 tarihinde indirildi, açıldı ve doğrulandı. Arşivlerle birlikte 15 yerel dosya yaklaşık 17,11 GB yer kaplıyor.

### Kurulum ve notebook

Proje, yerel `.venv` içinde Python 3.14.0 kullanır. Sade notebook, indirme ve
doğrulama için `src/pcam_classifier/download.py` içindeki yardımcıları çağırır. İndirme hücresi tüm resmî ayrımları ayrı klasörlere indirir, doğrulanmış dosyaları ve byte aralığı doğrulanmış tamamlanmış parçaları yeniden kullanır. Model ağırlığı indirilmez.
`requirements.txt` doğrudan bağımlılıkları sabitler; tüm alt bağımlılıkları kapsayan
bir kilit dosyası değildir. GPU kurulumu daha önce Windows üzerinde PyTorch `2.11.0+cu128`, CUDA 12.8 ve NVIDIA RTX 5060 Laptop GPU ile doğrulandı. Güncel notebook veri hazırlığı ve doğrulama için dört kısa kod hücresi içeriyor; dördü de başarıyla çalıştırıldı.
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
`notebooks/pcam_metastasis_classifier.ipynb` dosyasını proje kerneliyle açın.
Jupyter'ı kökten veya `notebooks/` içinden başlatın.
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
Notebook yalnızca importlar, veri yolu, indirme çağrısı ve sonuç özetini içeriyor.
Model eğitimi, kaydedilmiş ağırlık veya model değerlendirme metriği yok.
Sonraki geliştirme aşaması eğitim verisini incelemek.

### Yapı ve proje durumu

- `AGENTS.md`: proje geliştirme yönergeleri.
- `src/pcam_classifier/`: veri dosyası bilgileri ve tekrar kullanılabilir indirme/arşiv açma kodu.
- `notebooks/pcam_metastasis_classifier.ipynb`: adım adım genişletilecek tek notebook.
- `data/`: yerel veri notları; `raw/` Git dışında.
- `ILERLEME.md`: şu an boş; gelecekte sürümlere eklenen özellikler Türkçe kaydedilecek.

`data/processed/`, `models/` ve `reports/figures/` ihtiyaç oluşunca eklenecek.
Veriler, ağırlıklar ve `.venv/` Git dışında tutulur.
Henüz sürüm yayımlanmadı. İlk hedef: `v0.1.0-beta.1`.
Kararlı `v1.0.0` için açık kullanıcı onayı gerekir.
GitHub reposu: [pcam-metastasis-classifier](https://github.com/barisakk00/pcam-metastasis-classifier) (private, yalnızca yetkili hesaplar erişebilir).

### Lisans

Özgün proje kodu: [MIT](LICENSE), telif sahibi 2026 Baris AK.
PCam verisi: resmî PCam reposuna göre CC0; kod lisansından bağımsızdır.
Zenodo'nun genel MIT lisans metadata bilgisi farklıdır; [kaynak ve checksum notlarına](data/README.md) bakın.
Bağımlılıklar kendi lisanslarını korur. Önceden eğitilmiş ağırlık bulunmaz.

### Geliştirici

Baris AK

Yapay Zekâ ve Veri Mühendisliği Öğrencisi
