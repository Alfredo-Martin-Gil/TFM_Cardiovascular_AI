#!/usr/bin/env python3
"""Generate or verify the deterministic holdout evaluation report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imblearn  # noqa: E402
import numpy  # noqa: E402
import pandas  # noqa: E402
import sklearn  # noqa: E402

from cardiovascular_ai import DATASETS, evaluate_dataset  # noqa: E402


def build_report() -> str:
    report = {
        "scope": (
            "Technical holdout reproducibility only; not clinical validation, "
            "safety, effectiveness, calibration or deployment evidence."
        ),
        "environment": {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__,
            "imbalanced_learn": imblearn.__version__,
        },
        "evaluations": [evaluate_dataset(ROOT, spec) for spec in DATASETS],
    }
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = ROOT / "reports/holdout_metrics.json"
    report = build_report()

    if args.check:
        if not output.exists() or output.read_text(encoding="utf-8") != report:
            print("reports/holdout_metrics.json is stale", file=sys.stderr)
            return 1
        print("Holdout report is reproducible.")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
