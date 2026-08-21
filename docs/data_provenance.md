# Data provenance and redistribution caveats

This repository contains two files that predate the methodology repair. Their
byte-level identities are recorded so that results can be tied to exact inputs.

| File | Rows | SHA-256 | Closest documented source |
|---|---:|---|---|
| `data/cardio_train.csv` | 70,000 | `21a705d23381b0dfd6a6416da701b490744f1fc3b47e9ff3db3968c420ffa10c` | [Kaggle: Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) |
| `data/heart_disease.csv` | 4,238 | `1422308b8dcf8e96a6a6f87ac4779b1a427eb01aebf1e2702375d71b0b80f736` | [Kaggle: Framingham heart study dataset](https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset) |

The row counts, columns and target distributions match the linked dataset
descriptions, but this repository does not contain an original download receipt
or source manifest. The links are therefore provenance candidates rather than
cryptographic proof of origin.

The code licence does not automatically license the datasets. Before
redistributing or using either file beyond this educational repository, verify
the current upstream terms and any study-specific data-use obligations.

The tables use coded variables and contain no names, addresses or direct
patient identifiers in this repository. That does not establish that the source
data are anonymous under every legal or research-governance framework.
