# Methodology and evaluation boundary

## Locked design

- Task: two independent binary classification demonstrations.
- Split: stratified 80/20 holdout with random state 42.
- Learned preprocessing: median imputation followed by standardization.
- Class imbalance: deterministic SMOTE on the Framingham training partition
  only; no resampling for the near-balanced 70,000-row dataset.
- Model: logistic regression with the liblinear solver and fixed settings.
- Evaluation: a single untouched holdout, reported once.

The split occurs before the pipeline is fitted. Imputation values, scaler
parameters, synthetic SMOTE samples and model coefficients therefore derive
only from training rows. The test partition is used only for final prediction
and metric computation.

## Why the model is intentionally simple

A fixed logistic-regression baseline makes the leakage correction inspectable
and inexpensive to reproduce. This revision does not conduct hyperparameter
search or compare algorithms. Adding complexity before establishing provenance,
external validation and a prespecified evaluation protocol would create more
opportunities for optimistic bias without increasing clinical evidence.

## Metrics

The locked report includes ROC AUC, average precision, balanced accuracy,
sensitivity, specificity, precision, F1 and the confusion matrix. Metrics are
rounded only when serialized. No decision threshold was clinically selected;
the classifier's default 0.5 threshold is used.

## Limitations

- Both files are convenience copies of public datasets with incomplete
  collection metadata and uncertain representativeness.
- Random row splitting may place correlated or repeated source participants
  across partitions if the upstream data contain them; no group identifier is
  available to test this.
- There is no temporal, geographic or external validation.
- Subgroup performance, calibration, decision-curve utility and distribution
  shift are not assessed.
- SMOTE creates synthetic training vectors; it does not create clinical
  evidence or correct upstream sampling bias.
- The reported holdout is not a basis for clinical decision-making.

## Historical notebook correction

The prior notebook fitted preprocessing on the complete table and, for the
Framingham data, performed SMOTE before splitting. Its stored outputs were
removed because those results cannot support an unbiased holdout claim. The
replacement notebook delegates to the tested implementation in `src/`.
