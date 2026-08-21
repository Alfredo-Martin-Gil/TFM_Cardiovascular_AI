# Cardiovascular ML methodology audit

[![CI](https://github.com/Alfredo-Martin-Gil/TFM_Cardiovascular_AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Alfredo-Martin-Gil/TFM_Cardiovascular_AI/actions/workflows/ci.yml)

Reproducible re-analysis of two public cardiovascular datasets originally used
in a master's thesis notebook. The repository now prioritizes methodological
traceability over model complexity.

## What was repaired

The original notebook learned median values and scaling parameters before the
train/test split and applied SMOTE before splitting one dataset. That allowed
information derived from the eventual test set to influence training.

The canonical workflow now:

1. loads the raw table and separates predictors from the target;
2. performs a stratified train/test split first;
3. fits median imputation and standardization on training data only;
4. applies SMOTE only to the imbalanced Framingham training partition;
5. fits a fixed logistic-regression baseline;
6. evaluates once on the untouched test partition.

All learned transformations and optional resampling live inside an
`imblearn.pipeline.Pipeline`. The near-balanced 70,000-row cardiovascular
dataset does not use SMOTE.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/evaluate.py --check
python -m unittest discover -s tests -v
```

To deliberately regenerate the locked holdout report:

```bash
python scripts/evaluate.py
```

The machine-readable results are in
[`reports/holdout_metrics.json`](reports/holdout_metrics.json). They are a
reproducibility artefact for these exact files, split and environment—not
clinical performance estimates.

## Repository map

- `src/cardiovascular_ai/training.py`: authoritative split, pipeline and metrics
- `scripts/evaluate.py`: deterministic report generation and drift check
- `tests/`: leakage guards, contracts and report reproducibility checks
- `docs/methodology.md`: evaluation design and limitations
- `docs/data_provenance.md`: source candidates, hashes and licence caveats
- `TFM_Cardiovascular_Prediction.ipynb`: cleaned companion notebook using the
  canonical implementation

## Evidence boundaries

The source files are public secondary copies and contain no direct identifiers
in this repository, but their original collection and redistribution terms are
not fully documented here. No claim is made that the cohorts represent Canada,
Argentina or current clinical populations.

This retrospective educational analysis is not externally validated,
prospectively evaluated, calibrated for clinical use, deployed, or suitable for
diagnosis or treatment. It is not evidence of improved outcomes, safety,
fairness, regulatory compliance, or medical-device status.

## Resumen en español

La corrección separa los datos antes de aprender imputación o escalado y aplica
SMOTE únicamente dentro del entrenamiento del conjunto Framingham. El test queda
aislado hasta la evaluación final. Es una demostración metodológica, no una
herramienta clínica validada.

## License

Code is provided under the repository's MIT licence. Dataset rights and
attribution are separate; see [data provenance](docs/data_provenance.md).
