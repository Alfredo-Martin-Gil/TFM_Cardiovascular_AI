"""Canonical holdout evaluation with all learned steps confined to training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    relative_path: str
    target: str
    drop_columns: tuple[str, ...] = ()
    use_smote: bool = False


DATASETS = (
    DatasetSpec(
        name="cardio_70k",
        relative_path="data/cardio_train.csv",
        target="cardio",
        drop_columns=("id",),
        use_smote=False,
    ),
    DatasetSpec(
        name="framingham_10y_chd",
        relative_path="data/heart_disease.csv",
        target="TenYearCHD",
        use_smote=True,
    ),
)


def load_dataset(root: Path, spec: DatasetSpec) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(root / spec.relative_path, sep=";")
    if spec.target not in frame:
        raise ValueError(f"missing target column: {spec.target}")
    y = frame[spec.target].astype(int)
    X = frame.drop(columns=[spec.target, *spec.drop_columns], errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y


def split_raw(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split raw rows before any learned transformation or resampling."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_pipeline(use_smote: bool) -> Pipeline:
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(
        (
            "model",
            LogisticRegression(
                solver="liblinear",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        )
    )
    return Pipeline(steps)


def evaluate_dataset(root: Path, spec: DatasetSpec) -> dict[str, object]:
    X, y = load_dataset(root, spec)
    X_train, X_test, y_train, y_test = split_raw(X, y)
    pipeline = build_pipeline(spec.use_smote)
    pipeline.fit(X_train, y_train)

    probability = pipeline.predict_proba(X_test)[:, 1]
    prediction = pipeline.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()

    return {
        "dataset": spec.name,
        "random_state": RANDOM_STATE,
        "test_fraction": TEST_SIZE,
        "rows_total": int(len(X)),
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "features": int(X.shape[1]),
        "test_prevalence": round(float(y_test.mean()), 6),
        "smote_training_only": spec.use_smote,
        "model": "logistic_regression_liblinear",
        "roc_auc": round(float(roc_auc_score(y_test, probability)), 6),
        "average_precision": round(
            float(average_precision_score(y_test, probability)), 6
        ),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(y_test, prediction)), 6
        ),
        "sensitivity": round(float(tp / (tp + fn)), 6),
        "specificity": round(float(tn / (tn + fp)), 6),
        "precision": round(
            float(precision_score(y_test, prediction, zero_division=0)), 6
        ),
        "f1": round(float(f1_score(y_test, prediction, zero_division=0)), 6),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
