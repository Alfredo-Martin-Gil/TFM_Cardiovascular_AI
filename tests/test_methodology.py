import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardiovascular_ai.training import (
    DATASETS,
    build_pipeline,
    evaluate_dataset,
    load_dataset,
    split_raw,
)


class MethodologyTests(unittest.TestCase):
    def test_raw_split_has_disjoint_indices(self):
        X, y = load_dataset(ROOT, DATASETS[1])
        X_train, X_test, _, _ = split_raw(X, y)
        self.assertTrue(set(X_train.index).isdisjoint(X_test.index))
        self.assertEqual(len(X_train) + len(X_test), len(X))

    def test_smote_is_inside_pipeline_after_learned_transforms(self):
        pipeline = build_pipeline(use_smote=True)
        self.assertEqual(
            list(pipeline.named_steps),
            ["imputer", "scaler", "smote", "model"],
        )
        self.assertIsInstance(pipeline.named_steps["smote"], SMOTE)

    def test_balanced_dataset_does_not_force_smote(self):
        self.assertNotIn("smote", build_pipeline(use_smote=False).named_steps)
        self.assertFalse(DATASETS[0].use_smote)

    def test_scaler_learns_training_statistics_only(self):
        X = pd.DataFrame({"value": [0, 1, 2, 3, 4, 5, 6, 100, np.nan, 200]})
        y = pd.Series([0, 1] * 5)
        X_train, _, y_train, _ = split_raw(X, y)
        pipeline = build_pipeline(use_smote=False)
        pipeline.fit(X_train, y_train)
        imputed_train = SimpleImputer(strategy="median").fit_transform(X_train)
        self.assertAlmostEqual(
            pipeline.named_steps["scaler"].mean_[0],
            float(imputed_train.mean()),
        )

    def test_dataset_contracts(self):
        for spec in DATASETS:
            X, y = load_dataset(ROOT, spec)
            self.assertNotIn(spec.target, X.columns)
            self.assertEqual(set(y.unique()), {0, 1})

    def test_committed_report_matches_current_pipeline(self):
        report = json.loads(
            (ROOT / "reports/holdout_metrics.json").read_text(encoding="utf-8")
        )
        expected = [evaluate_dataset(ROOT, spec) for spec in DATASETS]
        self.assertEqual(report["evaluations"], expected)


if __name__ == "__main__":
    unittest.main()
