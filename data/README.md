# Local PCam data

`notebooks/download_check.ipynb` keeps the data path, download call
and verification summary, plus a short training-image preview. Detailed download, retry, checksum, extraction and
verification functions live in `src/pcam_classifier/download.py`. Completeness was rechecked on 2026-12-31 after restoring missing label files; the executed summary is saved in the notebook.

Continue exploration in `notebooks/preprocess.ipynb`, which reads the prepared training files independently without repeating downloads or integrity checks. Candidate training and model/hyperparameter comparison continue in `notebooks/validation.ipynb` using the same dataset reader and the official train/validation split. Test files are not used for this selection.

Running `download_check.ipynb` prepares all nine official files for `train`, `valid` and
`test`. Labels and slide metadata come from [Zenodo record 2546921](https://zenodo.org/records/2546921).
Image archives use the official Google Drive IDs also listed in the
[PyTorch PCam loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/pcam.py).
Both sources are required to match the original publisher MD5 values.
The total download is 8,046,729,391 bytes (about 8.05 GB).
Budget about 20 GB for archives, extracted HDF5 files and working room.
Data stays under the Git-ignored `data/raw/` directory:

```text
data/raw/
    train/
        camelyonpatch_level_2_split_train_x.h5.gz
        camelyonpatch_level_2_split_train_x.h5
        camelyonpatch_level_2_split_train_y.h5.gz
        camelyonpatch_level_2_split_train_y.h5
        camelyonpatch_level_2_split_train_meta.csv
    validation/
        camelyonpatch_level_2_split_valid_x.h5.gz
        camelyonpatch_level_2_split_valid_x.h5
        camelyonpatch_level_2_split_valid_y.h5.gz
        camelyonpatch_level_2_split_valid_y.h5
        camelyonpatch_level_2_split_valid_meta.csv
    test/
        camelyonpatch_level_2_split_test_x.h5.gz
        camelyonpatch_level_2_split_test_x.h5
        camelyonpatch_level_2_split_test_y.h5.gz
        camelyonpatch_level_2_split_test_y.h5
        camelyonpatch_level_2_split_test_meta.csv
```

The source filenames and result keys (`train`, `valid`, `test`) stay unchanged.
The `valid` split is stored in the `validation/` folder.
All three target folders are prepared before downloading. Metadata and labels
are fetched for every split before downloading the large image archives.
Legacy files in the flat `data/raw/` layout, including compressed and extracted
files and their `.part` files, are moved into the matching split folder on the
next call. No existing destination is overwritten; conflicting copies raise
an error so the user can choose which copy to keep.

The downloader validates each HTTP Content-Range and exact chunk length.
Failed or truncated chunks are retried up to five times. The three image
archives are prepared concurrently, and accepted chunks are kept under
`.parts/` until the complete file passes its publisher MD5.
The old validated 8 MiB cache is converted to 1 MiB chunks without downloading
those bytes again. Unverified old `.part` files or invalid archives are retained
under `.invalid` names instead of being appended blindly or deleted.

After assembly and a successful MD5 check, only generated chunk-cache files
are removed. Verified archives are retained. Gzip extraction must complete and
produce the expected HDF5 structure before the final HDF5 name is accepted.
`verify_pcam` reads all image records, checks image shapes/dtypes and binary
labels, counts metadata rows and rejects source-slide overlap between splits.
This verifies dataset preparation; it is not model training or clinical validation.

## Files and official splits

For each split, use these names unchanged:

- `camelyonpatch_level_2_split_<split>_x.h5.gz` → image dataset `x`.
- `camelyonpatch_level_2_split_<split>_y.h5.gz` → label dataset `y`.
- `camelyonpatch_level_2_split_<split>_meta.csv` → source-slide metadata.

The exact file sizes and MD5 values are recorded in
`src/pcam_classifier/project.py` from Zenodo's per-file metadata.
The [upstream checksum-table issue](https://github.com/basveeling/pcam/issues/1)
documents the reversed validation/test checksums in the GitHub README table.
We preserve the Zenodo filenames and per-file checksums, which also agree with
the [PyTorch PCam loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/pcam.py).
Do not swap filenames or combine and randomly repartition the official splits.
Downloading test files does not authorize using them for model selection;
test data is reserved for final evaluation.

## Sources and licensing

The [official PCam repository](https://github.com/basveeling/pcam) explicitly
states CC0 for the data and MIT for its repository code. The Zenodo record's
general license metadata lists MIT; this metadata discrepancy is recorded here
rather than treating the project's MIT code license as a dataset license.
Dataset files are not redistributed in this repository.

References:
[Veeling et al. (2018), Rotation Equivariant CNNs for Digital Pathology](https://arxiv.org/abs/1806.03962);
[Ehteshami Bejnordi et al. (2017), original CAMELYON16 study](https://doi.org/10.1001/jama.2017.14585).

## Verified local result — 2026-12-31

| Split | Images | Negative | Positive | Source slides |
| --- | ---: | ---: | ---: | ---: |
| train | 262,144 | 131,072 | 131,072 | 216 |
| validation | 32,768 | 16,399 | 16,369 | 54 |
| test | 32,768 | 16,391 | 16,377 | 129 |

All 327,680 image records were read. All nine publisher checksums passed; metadata row counts matched and source-slide intersections were empty. There are 15 complete files, including the six original gzip archives, totalling 17,107,444,071 bytes. No temporary chunk, partial-download or extraction files remain.

All six gzip archives also passed CRC validation, and their complete decompressed contents matched the local HDF5 files using SHA-256.
