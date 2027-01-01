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
Run `notebooks/validation.ipynb` for model/hyperparameter selection. Candidates learn only from the official train split and are ranked by validation loss. The initial candidates are a CNN with channels 16/32/64 at learning rates 0.001 and 0.0003, plus a smaller CNN with channels 8/16/32 at learning rate 0.001. The initial runs used Adam, BCEWithLogitsLoss, batch size 64, seed 42 and a one-epoch budget. The current notebook targets five total epochs per candidate, including the two additional widths, separate seed-43 repeats for the leading 16- and 32-channel candidates, and two weight-decay trials for the 32-channel CNN (nine initial runs, plus eight runs in the later sequential search: 17 total). Each independent candidate starts from scratch; the historical baseline checkpoint is preserved separately.

`epoch_budget` is the total target per candidate. Re-running skips completed candidates; increasing the budget adds only missing epochs. Each candidate keeps `config.json`, `best.pt`, `best_last.pt` and `best_history.json` under `models/weights/experiments/<name>/`. Changing model or hyperparameters requires a new experiment name. The ranked summary is `models/weights/experiments/comparison.json`. Checkpoints resume at completed epoch boundaries, including optimizer and random states. Use the current `num_workers=0` workflow; exact cross-hardware reproducibility is not guaranteed.
Start Jupyter in the root or `notebooks/`.
In `validation.ipynb`, imports come first, shared settings and the `experiments` list are in one cell, and `configs` is built immediately before `run_experiments`. Run cells from the top in the same kernel; after restarting the kernel, use Run All. An earlier six-cell revision was verified without adding epochs or changing checkpoint weights. The current sequential-search notebook has 18 executed code cells; per-setting selection uses paired-seed mean validation loss, while individual runs remain ranked by their own best loss.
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

The provisional candidate after the initial epoch was `kanal16-hiz0_001`; subsequent training updated its best checkpoint. This table records historical initial-epoch results. One epoch does not establish convergence or a final model choice. Lower learning rates may need more epochs. Test data was not used. Re-running the completed experiment budget was verified to preserve checkpoint files and add no epochs.

### Five-epoch validation comparison

All three candidates continued from epoch 3 to epoch 5 with their existing optimizer and random states; seed 42, batch size 64, model widths and learning rates were unchanged. The original first three history records were preserved. The full seven-cell notebook, including its final learning-curve cell, executed successfully in about 772 seconds. No test data was used.

| Candidate | Best epoch | Best validation loss | Accuracy at best epoch | Epoch 5 validation loss |
| --- | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 3 | 0.355901 | 84.20% | 0.361294 |
| kanal16-hiz0_001 | 2 | 0.377769 | 83.76% | 0.386645 |
| kanal8-hiz0_001 | 3 | 0.380343 | 83.16% | 0.437573 |

The extra epochs did not improve any candidate's best validation loss. The provisional choice remains `kanal16-hiz0_0003` at epoch 3. At epoch 5 its accuracy was 84.28%, but its loss of 0.361294 was worse than epoch 3, so the lower-loss checkpoint was retained. Training loss continued decreasing while validation loss fluctuated or rose; this suggests a generalization gap and does not justify a final model choice from accuracy alone. Review validation recall/F1/ROC-AUC and errors, and check repeatability before a final test evaluation.

[Train and validation loss curves in the notebook](notebooks/validation.ipynb)

### Initial detailed validation metrics

All three best-validation-loss checkpoints were evaluated on all 32,768 validation images with threshold 0.5 (logit 0). No weights or epoch counts changed. `evaluation.py` computes the metrics with `scikit-learn==1.10.0` (BSD-3-Clause); original project code remains MIT. The expanded 12-cell validation notebook executed successfully in about 30 seconds.

| Candidate | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 0.8815 | 0.7900 | 0.8940 | 0.8332 | 0.9298 | 0.9245 | 0.9245 |
| kanal16-hiz0_001 | 0.8733 | 0.7895 | 0.8857 | 0.8293 | 0.9189 | 0.9174 | 0.9174 |
| kanal8-hiz0_001 | 0.8405 | 0.8181 | 0.8450 | 0.8291 | 0.9162 | 0.9104 | 0.9104 |

PR-AUC is the trapezoidal area under the precision-recall curve. AP is average precision and uses recall-weighted precision without trapezoidal interpolation; they are recorded separately ([scikit-learn definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)). Ranking still uses validation loss. The leading model had TN=14,660, FP=1,739, FN=3,437 and TP=12,932. The smaller model missed fewer positives (FN=2,977) but produced more false positives (FP=2,542) at the same threshold. No new threshold or final model was selected.

The notebook includes confusion matrices, ROC/PR curves and four high-confidence false negatives/false positives from the leading model. These deliberately selected errors are not representative random samples, and probabilities are rounded and uncalibrated. Learning curves remain in the final cell. Metrics are saved locally in the ignored `models/weights/experiments/validation_metrics.json`; generated plots go to `reports/figures/`. Test data was not opened.

All 11 regression tests passed, including known metric values, score ties, no-positive predictions, sample order, partial batches and loading `best.pt` instead of the later checkpoint. This stage is recorded with the commit `feat: add validation metrics and error analysis`. The two proposed candidates were subsequently evaluated in the expanded comparison below.

### Expanded five-candidate comparison

After publishing the metric/error-analysis stage as `6f94adb`, two new candidates were trained from scratch: `kanal8-hiz0_0003` and `kanal32-hiz0_0003`. Both completed five full-data epochs with seed 42 and batch size 64. The original three candidates were skipped; their checkpoint bytes and complete histories stayed unchanged. Training, evaluation and all notebook plots completed in about 1,356 seconds. Test data was not used.

| Candidate | Parameters | Best epoch | Validation loss | Accuracy | Recall at 0.5 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| kanal32-hiz0_0003 | 111681 | 5 | 0.340361 | 85.28% | 77.55% | 0.9361 |
| kanal16-hiz0_0003 | 32801 | 3 | 0.355901 | 84.20% | 79.00% | 0.9298 |
| kanal16-hiz0_001 | 32801 | 2 | 0.377769 | 83.76% | 78.95% | 0.9189 |
| kanal8-hiz0_001 | 10641 | 3 | 0.380343 | 83.16% | 81.81% | 0.9162 |
| kanal8-hiz0_0003 | 10641 | 3 | 0.404112 | 81.30% | 75.31% | 0.9067 |

The new provisional loss-based leader is `kanal32-hiz0_0003` at epoch 5. Its precision is 91.69%, specificity 92.99%, F1 0.8403, PR-AUC 0.9392 and AP 0.9392. At threshold 0.5, FN increased from 3,437 for the previous leading model to 3,675, while FP decreased from 1,739 to 1,150. Higher accuracy therefore does not mean fewer missed positives. The smaller new candidate did not improve on the original small model within this five-epoch budget.

The expanded comparison is included in the validation-search commit; data and checkpoints remain local. The leading 16- and 32-channel candidates subsequently completed seed-43 repeats under the same five-epoch budget, as recorded below. No final model or threshold has been selected.

### Two-seed comparison

The independent `kanal16-hiz0_0003-tohum43` and `kanal32-hiz0_0003-tohum43` runs each completed five full-data epochs with seed 43 and batch size 64. Learning rate 0.0003, Adam, augmentation and official data splits stayed fixed. The existing five seed-42 experiments were skipped; their weights and histories stayed unchanged. All 13 notebook code cells, including validation evaluation and plots, completed in about 1,480 seconds.

| Channels | Seed | Best epoch | Validation loss | Accuracy | Recall at 0.5 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 42 | 3 | 0.355901 | 84.20% | 79.00% | 0.9298 |
| 16 | 43 | 4 | 0.413757 | 80.35% | 69.30% | 0.9136 |
| 32 | 42 | 5 | 0.340361 | 85.28% | 77.55% | 0.9361 |
| 32 | 43 | 5 | 0.387312 | 83.47% | 72.41% | 0.9293 |

Across seeds 42 and 43, mean validation loss ± sample standard deviation is **0.3848 ± 0.0409** for 16 channels and **0.3638 ± 0.0332** for 32 channels. Mean accuracy is 82.28% and 84.37%, respectively; mean recall is 74.15% and 74.98%. Each run uses its own best-loss checkpoint, not the last epoch automatically. These are two training repeats on the same validation set, not independent validation samples or evidence of statistical superiority.

At the end of this unregularized comparison, the 32-channel CNN was the provisional leading architecture and its seed-42 run was the best individual checkpoint; the later weight-decay comparison is below. Seed-43 precision/recall for 32 channels is 92.94%/72.41%, with 4,516 false negatives and 901 false positives. The validation threshold comparison for both 32-channel runs was subsequently completed below; no final threshold was chosen. Test data remains reserved for final evaluation, and neither the model nor threshold is final. Code, notebook outputs and figures are included in the validation-search commit; data and checkpoints remain local.

Manual candidates are defined in the notebook's initial `experiments` list. The later sequential search also generates candidates from the rate/decay lists shown in that notebook. Entries without `seed` use the top-level `seed = 42`; the two repeat entries explicitly use `"seed": 43`. Give a changed seed its own experiment name. `epoch_budget = 5` is the total target, so rerunning completed experiments does not add epochs. The seed summary is saved locally under `models/weights/experiments/seed_comparison.json`.

### Validation threshold comparison

Both best 32-channel checkpoints were evaluated at probability thresholds 0.3, 0.4 and 0.5 using the same original 32,768 validation examples. The notebook reuses its validation logits; no model was retrained. A probability equal to the threshold is positive. All 14 code cells completed in about 59 seconds, with all seven completed training runs skipped.

| Seed | Threshold | Accuracy | Precision | Recall | F1 | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.3 | 85.89% | 85.52% | 86.36% | 85.94% | 2393 | 2232 |
| 42 | 0.4 | 86.00% | 89.24% | 81.83% | 85.38% | 1615 | 2974 |
| 42 | 0.5 | 85.28% | 91.69% | 77.55% | 84.03% | 1150 | 3675 |
| 43 | 0.3 | 85.34% | 88.70% | 80.97% | 84.66% | 1689 | 3115 |
| 43 | 0.4 | 84.61% | 91.08% | 76.70% | 83.27% | 1230 | 3814 |
| 43 | 0.5 | 83.47% | 92.94% | 72.41% | 81.40% | 901 | 4516 |

Lowering the threshold from 0.5 to 0.3 reduced false negatives by 1,443 for seed 42 and 1,401 for seed 43, while adding 1,243 and 788 false positives. F1 was highest at 0.3 among these three thresholds in both runs; accuracy peaked at 0.4 for seed 42 and 0.3 for seed 43. This is not an exhaustive threshold search or a final operating-point decision. Loss, ROC-AUC, PR-AUC and AP stayed unchanged; default model-comparison metrics still use 0.5.

The results are stored locally in `models/weights/experiments/threshold_comparison.json`; all checkpoint weights and histories stayed unchanged. Five evaluation tests passed, including probability-to-logit threshold conversion, equality at the threshold, unchanged ranking metrics and invalid thresholds. No test data was used. README and progress updates are included in the validation-search commit.

The next recommended experiment is changing only `weight_decay` from 0 to 0.0001 for the 32-channel CNN, retaining learning rate 0.0003, five epochs, seeds 42/43 and the default evaluation threshold 0.5. This proposal was subsequently implemented and completed in the weight-decay comparison below, before final model/threshold selection.

### Weight-decay comparison

Adam now reads optional `weight_decay` from an experiment entry; omitted values remain 0, preserving previous configurations. `kanal32-hiz0_0003-ceza0_0001` and `kanal32-hiz0_0003-ceza0_0001-tohum43` trained from scratch for five full-data epochs each. Only weight decay changed to 0.0001; channels 32/64/128, learning rate 0.0003, batch size 64, augmentation and official data splits stayed fixed. Each model has 111,681 parameters. The experiment-name label `ceza` refers to weight decay.

| Weight decay | Seed | Best epoch | Validation loss | Accuracy | Recall at 0.5 | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 42 | 5 | 0.340361 | 85.28% | 77.55% | 0.9361 |
| 0.0 | 43 | 5 | 0.387312 | 83.47% | 72.41% | 0.9293 |
| 0.0001 | 42 | 5 | 0.318141 | 86.63% | 81.04% | 0.9430 |
| 0.0001 | 43 | 5 | 0.371705 | 83.98% | 73.96% | 0.9315 |

Mean validation loss across seeds 42/43 decreased from **0.3638** to **0.3449** (sample standard deviation 0.0332 vs 0.0379); mean accuracy increased from 84.37% to 85.30%, mean recall from 74.98% to 77.50%. Both individual seeds improved loss, accuracy, recall, F1 and ROC-AUC, while precision and specificity declined slightly. Seed-42 FN fell from 3,675 to 3,104 and FP rose from 1,150 to 1,276; seed-43 FN fell from 4,516 to 4,262 and FP rose from 901 to 989. These are two training repeats on the same validation split, not proof of statistical superiority or convergence.

The new provisional best individual checkpoint is `kanal32-hiz0_0003-ceza0_0001/best.pt` at epoch 5: loss 0.318141, accuracy 86.63%, precision 91.22%, recall 81.04%, F1 0.8583, ROC-AUC 0.9430 and PR-AUC/AP 0.9447. Model and threshold selection remain provisional. Reported training/validation losses are BCE; weight decay is applied by Adam during parameter updates.

All 15 notebook code cells completed in about 1,552 seconds. The original seven runs were skipped; their 14 checkpoint files and seven histories remained unchanged. Nine candidates now appear in the metrics and 3×3 plots. The original seed summary and threshold table still refer to `weight_decay=0` runs, and the new paired table is saved locally as `models/weights/experiments/decay_comparison.json`. Four experiment tests passed, covering actual weight-decay effects, optimizer-state persistence, resume and changed-setting rejection. No dependencies or external assets were added; test data was not used. Code, notebook outputs and figures are included in the validation-search commit; data and checkpoints remain local.

The user subsequently authorized a focused two-stage learning-rate/weight-decay search before transfer learning. Eight new seed-42/43 trials subsequently completed in the sequential search below. A pretrained-model comparison and final model/threshold selection remain future work.

### Sequential learning-rate and weight-decay search

Eight new independent runs completed five full-data epochs each (40 new epochs). Channels 32/64/128, 111,681 parameters, Adam, batch size 64, augmentation and official splits stayed fixed. Both seeds 42 and 43 were used for every new setting. All model-comparison metrics use threshold 0.5; the test split was not used.

First, rates 0.0001 and 0.001 were tested at weight decay 0.0001 and compared with the existing 0.0003 pair. Each run contributes its own minimum-loss checkpoint. Setting selection uses the two-seed mean, not the lowest single run:

| Learning rate | Mean validation loss | Sample std | Mean accuracy |
| ---: | ---: | ---: | ---: |
| 0.001 | 0.335911 | 0.024227 | 85.46% |
| 0.0003 | 0.344923 | 0.037876 | 85.30% |
| 0.0001 | 0.396955 | 0.013427 | 81.85% |

Rate **0.001** was selected. Only at that rate, weight decays 0.00001 and 0.001 were tested against the existing 0.0001 pair:

| Weight decay | Mean validation loss | Sample std | Mean accuracy |
| ---: | ---: | ---: | ---: |
| 0.0001 | 0.335911 | 0.024227 | 85.46% |
| 0.00001 | 0.365652 | 0.010140 | 84.00% |
| 0.001 | 0.376416 | 0.013114 | 82.33% |

The provisional mean-based choice is **32 base channels, learning rate 0.001, weight decay 0.0001**. Mean loss improved from 0.344923 for the previous reference to 0.335911, and mean accuracy from 85.30% to 85.46%. The effect differs by seed: rate 0.0003 is slightly ahead on seed 42 (0.318141 vs 0.318780), while rate 0.001 is ahead on seed 43 (0.353042 vs 0.371705). These two repeats do not establish statistical superiority or convergence; this five-epoch sequential search does not test every rate/decay combination.

The lowest individual loss across all 17 runs remains `kanal32-hiz0_0003-ceza0_0001` (0.318141). The notebook clearly separates that ranking from setting selection. For error examples it uses a fixed seed-42 representative of the mean-selected setting, `kanal32-hiz0_001-ceza0_0001/best.pt`: loss 0.318780, accuracy 86.72%, precision 93.96%, recall 78.47%, F1 0.8552 and ROC-AUC 0.9473. It does not select the most favorable seed separately. The selected pair's seed-43 checkpoint is epoch 2, not the last epoch, with loss 0.353042 and accuracy 84.19%.

`create_experiments` generates parameter/value names; `compare_settings` requires complete seed pairs and equal epoch/batch budgets and returns mean loss, sample standard deviation and mean accuracy. Six experiment tests passed, including paired-mean selection and incomplete/mismatched comparison rejection. Notebook cells show both training stages and the selected rate. Repeating the second-stage cell rebuilds the list without duplicate entries.

The original execution trained the eight runs and completed all 18 code cells in **6,059 seconds** (about 101 minutes). A clean-kernel verification after presentation/representative-selection edits completed in **150 seconds**, reusing all trained checkpoints without adding epochs. The original nine runs' 18 checkpoint files and nine histories stayed unchanged. All 17 candidates have full validation metrics and loss curves; confusion/loss plot grids resize to the candidate count. The original seed, threshold and first weight-decay tables still cover their historical runs and remained unchanged.

The phase summaries are local `models/weights/experiments/learning_rate_comparison.json` and `decay_search_comparison.json`. Data, weights and run JSON remain outside Git. No dependencies or external assets were added. No version tag or release has been created. README and Turkish progress entries are current; model/threshold selection remains provisional.

The recommended next step is comparing rates 0.0003 and 0.001 at weight decay 0.0001 with a third seed (44), because the average difference is small and the per-seed rankings differ. That verification has not been run. A pretrained-model transfer-learning comparison follows; test data stays reserved for final evaluation.

### Git snapshot

The commit `feat: expand CNN validation and hyperparameter search` records the channel/seed comparisons, threshold analysis, weight-decay support, sequential rate/decay search, executed notebook, figures and regression tests. All **16 tests passed** on 2027-01-02. Raw data, model weights, local run JSON, private `docs/`, the environment and `ornek.ipynb` remain outside Git. Original code remains MIT; PCam data is separately CC0. No release, version tag or final test-set evaluation has been created.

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
Model/hiperparametre seçimi için `notebooks/validation.ipynb` dosyasını çalıştırın. Adaylar yalnızca resmî train ayrımından öğrenir, validation kaybına göre sıralanır. İlk adaylar 16/32/64 kanallı CNN için 0.001 ve 0.0003 öğrenme hızları, ayrıca 8/16/32 kanallı küçük CNN için 0.001 öğrenme hızıdır. İlk çalıştırmalar Adam, BCEWithLogitsLoss, batch boyutu 64, seed 42 ve bir epoch bütçesi kullandı. Güncel notebook her aday için toplam beş epoch hedefler; iki ek genişlik, öndeki 16/32 kanallı adayların ayrı seed 43 tekrarları ve 32 kanallı CNN’in iki weight decay deneyi de listede yer alır (ilk dokuz çalıştırma ve sonraki sıralı taramada sekiz ek çalıştırma: toplam 17). Her bağımsız aday sıfırdan başlar; eski başlangıç modeli ayrı korunur.

`epoch_budget`, aday başına toplam hedef epoch sayısıdır. Yeniden çalıştırmak tamamlanan adayları atlar; bütçe artırılırsa yalnızca eksik epoch’lar eklenir. Her aday `models/weights/experiments/<name>/` altında `config.json`, `best.pt`, `best_last.pt` ve `best_history.json` dosyalarını tutar. Model veya hiperparametre değişirse yeni deney adı gerekir. Sıralı özet `models/weights/experiments/comparison.json` dosyasındadır. Checkpoint’ler optimizer ve rastgelelik durumları dahil son tamamlanan epoch’tan devam eder. Mevcut `num_workers=0` akışını kullanın; farklı donanımlar arasında birebir aynı sonuç garanti edilmez.
Jupyter'ı kökten veya `notebooks/` içinden başlatın.
`validation.ipynb` içinde önce importlar, ardından aynı hücrede ortak ayarlar ve `experiments` listesi bulunur; `configs`, `run_experiments` çağrısından hemen önce oluşturulur. Hücreleri aynı kernelde yukarıdan aşağı çalıştırın; kernel yeniden başlatıldıktan sonra Run All kullanın. Önceki altı kod hücreli düzenleme, epoch eklenmeden ve ağırlıklar değiştirilmeden doğrulanmıştı. Güncel sıralı tarama notebookunda 18 çalıştırılmış kod hücresi var; ayarlar iki-seed ortalama validation kaybıyla seçilirken tekil çalıştırmalar kendi en iyi kayıplarıyla sıralanır.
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

İlk epoch sonundaki geçici aday `kanal16-hiz0_001` idi; sonraki eğitim en iyi checkpoint’ini güncelledi. Bu tablo ilk epoch’un tarihsel sonuçlarını kaydeder. Tek epoch yakınsamayı veya nihai model seçimini göstermez. Düşük öğrenme hızları daha fazla epoch gerektirebilir. Test verisi kullanılmadı. Tamamlanmış deney bütçesini yeniden çalıştırmanın checkpoint dosyalarını koruduğu ve epoch eklemediği doğrulandı.

### Beş epoch validation karşılaştırması

Üç aday da mevcut optimizer ve rastgelelik durumlarıyla üçüncü epoch’tan beşinciye devam etti; seed 42, batch boyutu 64, model genişlikleri ve öğrenme hızları aynı kaldı. İlk üç epoch’un özgün geçmiş kayıtları korundu. Son kayıp eğrisi hücresi dahil yedi kod hücreli notebook yaklaşık 772 saniyede başarıyla çalıştı. Test verisi kullanılmadı.

| Aday | En iyi epoch | En iyi validation kaybı | En iyi epoch accuracy | Epoch 5 validation kaybı |
| --- | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 3 | 0.355901 | %84.20 | 0.361294 |
| kanal16-hiz0_001 | 2 | 0.377769 | %83.76 | 0.386645 |
| kanal8-hiz0_001 | 3 | 0.380343 | %83.16 | 0.437573 |

Ek epoch’lar hiçbir adayın en düşük validation kaybını iyileştirmedi. Geçici seçim üçüncü epoch’taki `kanal16-hiz0_0003` olarak kaldı. Bu adayın beşinci epoch accuracy’si %84,28 olsa da 0.361294 kaybı üçüncü epoch’tan kötüydü; düşük kayıplı checkpoint korundu. Eğitim kaybı düşmeye devam ederken validation kaybı dalgalandı veya yükseldi; bu, genelleme farkına işaret eder ve yalnızca accuracy ile nihai seçim yapmayı haklı çıkarmaz. Son test değerlendirmesinden önce validation recall/F1/ROC-AUC ve hata örnekleri incelenmeli, tekrarlanabilirlik kontrol edilmelidir.

[Notebooktaki train ve validation kayıp eğrileri](notebooks/validation.ipynb)

### İlk ayrıntılı validation metrikleri

Üç adayın en düşük validation kaybına sahip checkpoint’leri, 32.768 validation görüntüsünün tamamında 0,5 eşiğiyle (logit 0) değerlendirildi. Ağırlıklar ve epoch sayıları değişmedi. `evaluation.py`, metrikleri `scikit-learn==1.10.0` (BSD-3-Clause) ile hesaplıyor; özgün proje kodu MIT olarak kaldı. Genişletilen 12 kod hücreli validation notebooku yaklaşık 30 saniyede başarıyla çalıştı.

| Aday | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kanal16-hiz0_0003 | 0.8815 | 0.7900 | 0.8940 | 0.8332 | 0.9298 | 0.9245 | 0.9245 |
| kanal16-hiz0_001 | 0.8733 | 0.7895 | 0.8857 | 0.8293 | 0.9189 | 0.9174 | 0.9174 |
| kanal8-hiz0_001 | 0.8405 | 0.8181 | 0.8450 | 0.8291 | 0.9162 | 0.9104 | 0.9104 |

PR-AUC, precision-recall eğrisinin trapez alanıdır. AP, trapez interpolasyonu yerine recall artışlarıyla ağırlıklandırılmış precision ortalamasıdır; ayrı kaydedilirler ([scikit-learn tanımı](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)). Sıralama hâlâ validation kaybına göre yapılır. Öndeki modelde TN=14.660, FP=1.739, FN=3.437 ve TP=12.932 bulundu. Küçük model aynı eşikte daha az pozitif kaçırdı (FN=2.977), fakat daha fazla yanlış pozitif üretti (FP=2.542). Yeni eşik veya nihai model seçilmedi.

Notebookta confusion matrix, ROC/PR eğrileri ve öndeki modelin emin göründüğü dört false negative/false positive örneği bulunur. Bilerek seçilen bu hatalar temsili rastgele örneklem değildir; olasılıklar yuvarlatılmıştır ve kalibre edilmemiştir. Kayıp eğrileri son hücrede kalır. Metrikler yerelde Git dışında tutulan `models/weights/experiments/validation_metrics.json` dosyasına, grafikler `reports/figures/` klasörüne kaydedilir. Test verisi açılmadı.

Bilinen metrik değerleri, eşit skorlar, pozitif tahmin bulunmaması, örnek sırası, son kısmi batch ve son checkpoint yerine `best.pt` yükleme dahil 11 regresyon testi geçti. Bu aşama `feat: add validation metrics and error analysis` mesajlı commit kapsamında kaydedilir. Önerilen iki aday daha sonra aşağıdaki genişletilmiş karşılaştırmada değerlendirildi.

### Genişletilmiş beş aday karşılaştırması

Metrik/hata analizi aşaması `6f94adb` ile yayımlandıktan sonra `kanal8-hiz0_0003` ve `kanal32-hiz0_0003` adayları sıfırdan eğitildi. İkisi de seed 42 ve batch boyutu 64 ile tam veride beş epoch tamamladı. Mevcut üç aday atlandı; checkpoint baytları ve geçmişleri aynen korundu. Eğitim, değerlendirme ve notebook grafiklerinin tamamlanması yaklaşık 1.356 saniye sürdü. Test verisi kullanılmadı.

| Aday | Parametre | En iyi epoch | Validation kaybı | Accuracy | 0,5 eşikte recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| kanal32-hiz0_0003 | 111681 | 5 | 0.340361 | 85.28% | 77.55% | 0.9361 |
| kanal16-hiz0_0003 | 32801 | 3 | 0.355901 | 84.20% | 79.00% | 0.9298 |
| kanal16-hiz0_001 | 32801 | 2 | 0.377769 | 83.76% | 78.95% | 0.9189 |
| kanal8-hiz0_001 | 10641 | 3 | 0.380343 | 83.16% | 81.81% | 0.9162 |
| kanal8-hiz0_0003 | 10641 | 3 | 0.404112 | 81.30% | 75.31% | 0.9067 |

Validation kaybına göre yeni geçici lider, beşinci epoch’taki `kanal32-hiz0_0003`. Precision %91,69, specificity %92,99, F1 0.8403, PR-AUC 0.9392 ve AP 0.9392. 0,5 eşikte önceki liderin 3.437 olan FN sayısı 3.675’e çıkarken FP 1.739’dan 1.150’ye düştü. Dolayısıyla daha yüksek accuracy, daha az pozitif kaçırmak anlamına gelmiyor. Küçük yeni aday, bu beş epoch bütçesinde önceki küçük modeli iyileştirmedi.

Genişletilmiş karşılaştırmanın kodu, notebook çıktıları ve grafikleri validation taraması commit’i kapsamındadır; veri ve checkpoint’ler yerelde kalır. Öndeki 16 ve 32 kanallı adaylar daha sonra aynı beş epoch bütçesinde seed 43 tekrarlarını tamamladı; sonuçlar aşağıda kayıtlıdır. Nihai model veya eşik seçilmedi.

### İki seed ile karşılaştırma

Bağımsız `kanal16-hiz0_0003-tohum43` ve `kanal32-hiz0_0003-tohum43` deneyleri seed 43 ve batch boyutu 64 ile tam veride beşer epoch tamamladı. Öğrenme hızı 0,0003, Adam, augmentation ve resmî veri ayrımları sabit kaldı. Mevcut beş seed 42 deneyi atlandı; ağırlıkları ve geçmişleri değişmedi. Validation değerlendirmesi ve grafikler dahil notebookun 13 kod hücresi yaklaşık 1.480 saniyede tamamlandı.

| Kanal | Seed | En iyi epoch | Validation kaybı | Accuracy | 0,5 eşikte recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 42 | 3 | 0.355901 | 84.20% | 79.00% | 0.9298 |
| 16 | 43 | 4 | 0.413757 | 80.35% | 69.30% | 0.9136 |
| 32 | 42 | 5 | 0.340361 | 85.28% | 77.55% | 0.9361 |
| 32 | 43 | 5 | 0.387312 | 83.47% | 72.41% | 0.9293 |

Seed 42 ve 43 için validation kaybı ortalaması ± örneklem standart sapması 16 kanalda **0,3848 ± 0,0409**, 32 kanalda **0,3638 ± 0,0332**. Ortalama accuracy sırasıyla %82,28 ve %84,37; ortalama recall %74,15 ve %74,98. Her çalıştırmada otomatik olarak son epoch değil, o çalıştırmanın en düşük kayıplı checkpoint’i kullanılır. Bunlar aynı validation kümesinde iki eğitim tekrarıdır; bağımsız validation örneklemleri veya istatistiksel üstünlük kanıtı değildir.

Bu düzenlileştirmesiz karşılaştırma sonunda geçici öndeki mimari 32 kanallı CNN, en iyi tek checkpoint seed 42 çalıştırmasıydı; sonraki weight decay karşılaştırması aşağıdadır. 32 kanallı seed 43 modelinin precision/recall değerleri %92,94/%72,41; yanlış negatif sayısı 4.516, yanlış pozitif sayısı 901. İki 32 kanallı çalıştırmada validation eşik karşılaştırması aşağıda tamamlandı; nihai eşik seçilmedi. Test verisi son değerlendirmeye ayrılmıştır; model ve eşik nihai değildir. Kod, notebook çıktıları ve grafikler validation taraması commit’i kapsamındadır; veri ve checkpoint’ler yereldedir.

Elle eklenen adaylar notebooktaki ilk `experiments` listesinde tanımlanır. Sonraki sıralı tarama, aynı notebookta görünen hız/ceza listelerinden de aday üretir. `seed` içermeyen girdiler üstteki `seed = 42` değerini kullanır; iki tekrar girdisi açıkça `"seed": 43` kullanır. Seed değişince ayrı deney adı verin. `epoch_budget = 5` toplam hedeftir; tamamlanan deneyleri yeniden çalıştırmak epoch eklemez. Seed özeti yerelde `models/weights/experiments/seed_comparison.json` dosyasına kaydedilir.

### Validation karar eşiği karşılaştırması

En iyi iki 32 kanallı checkpoint, aynı 32.768 validation örneğinde 0,3 / 0,4 / 0,5 olasılık eşiklerinde karşılaştırıldı. Notebook mevcut validation logitlerini kullanır; hiçbir model yeniden eğitilmedi. Olasılık eşiğe eşitse pozitif kabul edilir. Tamamlanmış yedi eğitimin atlandığı notebookta 14 kod hücresi yaklaşık 59 saniyede tamamlandı.

| Seed | Eşik | Accuracy | Precision | Recall | F1 | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.3 | 85.89% | 85.52% | 86.36% | 85.94% | 2393 | 2232 |
| 42 | 0.4 | 86.00% | 89.24% | 81.83% | 85.38% | 1615 | 2974 |
| 42 | 0.5 | 85.28% | 91.69% | 77.55% | 84.03% | 1150 | 3675 |
| 43 | 0.3 | 85.34% | 88.70% | 80.97% | 84.66% | 1689 | 3115 |
| 43 | 0.4 | 84.61% | 91.08% | 76.70% | 83.27% | 1230 | 3814 |
| 43 | 0.5 | 83.47% | 92.94% | 72.41% | 81.40% | 901 | 4516 |

0,5’ten 0,3’e geçiş, seed 42’de yanlış negatif sayısını 1.443, seed 43’te 1.401 azalttı; karşılığında 1.243 ve 788 ek yanlış pozitif oluştu. Denenen üç eşikte F1 iki çalıştırmada da 0,3’te en yüksek; accuracy seed 42’de 0,4, seed 43’te 0,3’te en yüksek. Bu kapsamlı bir eşik araması veya nihai karar eşiği seçimi değildir. Kayıp, ROC-AUC, PR-AUC ve AP değişmedi; varsayılan model karşılaştırma metrikleri hâlâ 0,5 kullanır.

Sonuçlar yerelde `models/weights/experiments/threshold_comparison.json` dosyasına kaydedildi; checkpoint ağırlıkları ve geçmişleri değişmedi. Olasılık eşiğinin logite dönüşümü, eşitlik durumu, sabit sıralama metrikleri ve geçersiz eşikler dahil beş değerlendirme testi geçti. Test verisi kullanılmadı. README ve ilerleme güncellemeleri validation taraması commit’i kapsamındadır.

Önerilen sonraki deney, 32 kanallı CNN’de yalnızca `weight_decay` değerini 0’dan 0,0001’e değiştirmek; öğrenme hızı 0,0003, beş epoch, seed 42/43 ve varsayılan değerlendirme eşiği 0,5 olarak kalacak. Bu öneri, nihai model/eşik seçiminden önce aşağıdaki weight decay karşılaştırmasında uygulandı ve tamamlandı.

### Weight decay karşılaştırması

Adam artık deney girdisindeki isteğe bağlı `weight_decay` ayarını kullanıyor; belirtilmezse önceki yapılandırmaları koruyarak 0 alıyor. `kanal32-hiz0_0003-ceza0_0001` ve `kanal32-hiz0_0003-ceza0_0001-tohum43` sıfırdan tam veride beşer epoch eğitildi. Yalnızca weight decay 0,0001 oldu; kanallar 32/64/128, öğrenme hızı 0,0003, batch boyutu 64, augmentation ve resmî veri ayrımları sabit kaldı. Her model 111.681 parametreye sahip. Deney adındaki `ceza`, weight decay ayarını ifade ediyor.

| Weight decay | Seed | En iyi epoch | Validation kaybı | Accuracy | 0,5 eşikte recall | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 42 | 5 | 0.340361 | 85.28% | 77.55% | 0.9361 |
| 0.0 | 43 | 5 | 0.387312 | 83.47% | 72.41% | 0.9293 |
| 0.0001 | 42 | 5 | 0.318141 | 86.63% | 81.04% | 0.9430 |
| 0.0001 | 43 | 5 | 0.371705 | 83.98% | 73.96% | 0.9315 |

Seed 42/43 ortalama validation kaybı **0,3638**’den **0,3449**’a indi (örneklem standart sapması 0,0332 ve 0,0379); ortalama accuracy %84,37’den %85,30’a, ortalama recall %74,98’den %77,50’ye çıktı. İki seed’de de kayıp, accuracy, recall, F1 ve ROC-AUC iyileşti; precision ve specificity biraz azaldı. Seed 42’de FN 3.675 → 3.104, FP 1.150 → 1.276; seed 43’te FN 4.516 → 4.262, FP 901 → 989 oldu. Bunlar aynı validation ayrımında iki eğitim tekrarıdır; istatistiksel üstünlük veya yakınsama kanıtı değildir.

Yeni geçici en iyi tek checkpoint, beşinci epoch’taki `kanal32-hiz0_0003-ceza0_0001/best.pt`: kayıp 0,318141, accuracy %86,63, precision %91,22, recall %81,04, F1 0,8583, ROC-AUC 0,9430 ve PR-AUC/AP 0,9447. Model ve eşik seçimi geçici. Gösterilen eğitim/validation kayıpları BCE’dir; weight decay Adam’ın parametre güncellemesinde uygulanır.

Notebookun 15 kod hücresi yaklaşık 1.552 saniyede tamamlandı. Önceki yedi çalıştırma atlandı; 14 checkpoint dosyası ve yedi geçmiş kaydı değişmedi. Metriklerde ve 3×3 grafiklerde artık dokuz aday var. Önceki seed özeti ve eşik tablosu `weight_decay=0` kayıtlarını göstermeye devam ediyor; yeni eşleştirilmiş tablo yerelde `models/weights/experiments/decay_comparison.json` olarak kaydedildi. Gerçek weight decay etkisi, optimizer kaydı, devam eğitimi ve ayar değişikliği reddi dahil dört deney testi geçti. Dependency veya haricî içerik eklenmedi; test verisi kullanılmadı. Kod, notebook çıktıları ve grafikler validation taraması commit’i kapsamındadır; veri ve checkpoint’ler yereldedir.

Kullanıcı daha sonra transfer learning öncesinde iki aşamalı, odaklı hız/ceza taramasına izin verdi. Sekiz yeni seed 42/43 çalıştırması aşağıdaki sıralı taramada tamamlandı. Önceden eğitilmiş model karşılaştırması ve nihai model/eşik seçimi sonraki işler arasında.

### Sıralı öğrenme hızı ve ceza taraması

Sekiz yeni bağımsız çalıştırma tam veride beşer epoch tamamladı (40 yeni epoch). Kanallar 32/64/128, 111.681 parametre, Adam, batch boyutu 64, augmentation ve resmî ayrımlar sabit kaldı. Her yeni ayar seed 42 ve 43 ile denendi. Tüm model karşılaştırma metriklerinde eşik 0,5; test ayrımı kullanılmadı.

Önce ceza 0,0001 sabitken hız 0,0001 ve 0,001 denendi, mevcut 0,0003 çiftiyle karşılaştırıldı. Her çalıştırmada kendi en düşük kayıplı checkpoint’i kullanılır. Ayar seçimi en düşük tekil sonuca değil, iki-seed ortalamasına dayanır:

| Öğrenme hızı | Ortalama validation kaybı | Örneklem std | Ortalama accuracy |
| ---: | ---: | ---: | ---: |
| 0.001 | 0.335911 | 0.024227 | 85.46% |
| 0.0003 | 0.344923 | 0.037876 | 85.30% |
| 0.0001 | 0.396955 | 0.013427 | 81.85% |

Hız **0,001** seçildi. Yalnızca bu hızda ceza 0,00001 ve 0,001, mevcut 0,0001 çiftiyle karşılaştırıldı:

| Weight decay | Ortalama validation kaybı | Örneklem std | Ortalama accuracy |
| ---: | ---: | ---: | ---: |
| 0.0001 | 0.335911 | 0.024227 | 85.46% |
| 0.00001 | 0.365652 | 0.010140 | 84.00% |
| 0.001 | 0.376416 | 0.013114 | 82.33% |

Ortalama üzerinden geçici seçim: **32 temel kanal, öğrenme hızı 0,001, ceza 0,0001**. Ortalama kayıp önceki referansın 0,344923 değerinden 0,335911’e, ortalama accuracy %85,30’dan %85,46’ya iyileşti. Etki seed’e göre farklı: seed 42’de hız 0,0003 çok az önde (0,318141 ve 0,318780), seed 43’te hız 0,001 önde (0,353042 ve 0,371705). İki tekrar istatistiksel üstünlük veya yakınsama kanıtı değildir; beş epoch’luk bu sıralı aramada tüm hız/ceza birleşimleri denenmedi.

17 çalıştırmadaki en düşük tekil kayıp hâlâ `kanal32-hiz0_0003-ceza0_0001` kaydında (0,318141). Notebook bu sıralamayı ayar seçiminden ayırır. Hata örneklerinde, ortalamayla seçilen ayarın sabit seed 42 temsilcisi `kanal32-hiz0_001-ceza0_0001/best.pt` kullanılır: kayıp 0,318780, accuracy %86,72, precision %93,96, recall %78,47, F1 0,8552 ve ROC-AUC 0,9473. En elverişli seed ayrıca seçilmez. Seçilen çiftin seed 43 checkpoint’i son epoch değil ikinci epoch’tadır; kayıp 0,353042, accuracy %84,19.

`create_experiments` parametre/değer içeren adları üretir; `compare_settings` tam seed çiftleri ve eşit epoch/batch bütçesi isteyerek ortalama kayıp, örneklem standart sapması ve ortalama accuracy döndürür. Ortalamaya göre seçim ve eksik/uyumsuz karşılaştırmaların reddi dahil altı deney testi geçti. Notebookta her iki eğitim aşaması ve seçilen hız görünür. İkinci aşama hücresi tekrar çalıştırıldığında liste yeniden kurulur; yinelenen kayıt eklenmez.

İlk çalıştırma sekiz deneyi eğitip 18 kod hücresini **6.059 saniyede** (yaklaşık 101 dakika) tamamladı. Sunum/temsilci seçimi düzenlemelerinden sonraki temiz-kernel kontrolü **150 saniyede**, tüm checkpoint’leri yeniden kullanıp epoch eklemeden tamamlandı. Önceki dokuz adayın 18 checkpoint dosyası ve dokuz geçmişi değişmedi. 17 adayın tamamında validation metrikleri ve kayıp eğrileri var; confusion/kayıp grafiklerinin satır sayısı aday sayısına uyarlanır. Önceki seed, eşik ve ilk ceza tabloları kendi tarihsel çalıştırmalarını kapsar ve değişmedi.

Aşama özetleri yerelde `models/weights/experiments/learning_rate_comparison.json` ve `decay_search_comparison.json` dosyalarında. Veri, ağırlıklar ve çalışma JSON dosyaları Git dışında. Dependency veya haricî içerik eklenmedi. Sürüm tag’i veya Release oluşturulmadı. README ve Türkçe ilerleme kaydı güncel; model/eşik seçimi hâlâ geçici.

Önerilen sonraki adım, ortalama fark küçük ve seed sıralamaları farklı olduğu için ceza 0,0001 sabitken hız 0,0003 ve 0,001’i üçüncü seed (44) ile karşılaştırmak. Bu doğrulama henüz çalıştırılmadı. Ardından önceden eğitilmiş modelle transfer learning karşılaştırması gelir; test son değerlendirmeye ayrılmış kalır.

### Git kaydı

`feat: expand CNN validation and hyperparameter search` commit’i; kanal/seed karşılaştırmalarını, eşik analizini, weight decay desteğini, sıralı hız/ceza taramasını, çalıştırılmış notebooku, grafikleri ve regresyon testlerini kaydeder. 2 Ocak 2027 tarihinde **16 testin tamamı geçti**. Ham veri, model ağırlıkları, yerel çalışma JSON dosyaları, özel `docs/`, ortam ve `ornek.ipynb` Git dışında. Özgün kod MIT; PCam verisi ayrı olarak CC0. Release, sürüm tag’i veya son test-kümesi değerlendirmesi oluşturulmadı.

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
