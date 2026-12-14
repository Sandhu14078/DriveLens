# French motor liability data

DriveLens uses the freMTPL2 tables from C. Dutang and A. Charpentier, [CASdatasets](https://github.com/dutangc/CASdatasets) (2018). The source tables stay local. From the repository root, `python -m drivelens.download` fetches and checks all four files. The full training command runs this step automatically.

| Source | Files | Host license label |
| --- | --- | --- |
| [Karan Sarpal on Kaggle](https://www.kaggle.com/datasets/karansarpal/fremtpl2-french-motor-tpl-insurance-claims), version 1 | Policy and payment CSVs | GPL 2 |
| OpenML [41214](https://www.openml.org/d/41214) and [41215](https://www.openml.org/d/41215), version 1 | Policy and payment ARFFs | CC0 |

The CSVs contain 678,013 policy rows and 26,639 payments. One region label in the CSV represents two region codes, and some exposure values are rounded. The pipeline checks policy keys, all other policy fields and each payment against OpenML before restoring region codes and exposure precision.

## Manual import

If a host is unavailable, place the original files at these paths and rerun `python -m drivelens.download`.

```
data/raw/freMTPL2freq.csv
data/raw/freMTPL2sev.csv
data/freMTPL2freq.arff
data/freMTPL2sev.arff
```

The downloader also accepts the two ARFF files compressed individually as `.arff.gz`. It compares the uncompressed contents with the SHA-256 digests in [download.py](../drivelens/download.py). If a checksum fails, check the release and download the unchanged file again. Opening and saving a CSV in a spreadsheet can alter its contents.
