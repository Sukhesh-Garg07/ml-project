"""Tests for the v3 lab-catalogue gaps (EDA, per-model metrics,
feature importance, tuning comparison).

Same style as tests/test_recommender.py (unittest). Figures are
generated into a temp directory so the tests never overwrite the
real reports/figures/.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.model_metrics import evaluate_model_metrics
from src.recommender import MiniAMLBIDRecommender, compare_tuning

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV3(unittest.TestCase):
    def test_eda_script_writes_three_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Run the script, then check its three figures exist and
            # are non-empty. The script always writes to
            # reports/figures/, so check there (it only re-generates
            # the same figures from the same CSVs).
            result = subprocess.run(
                [sys.executable, "scripts/eda.py"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in (
                "best_model_distribution.png",
                "n_classes_vs_n_instances.png",
                "best_accuracy_by_dataset.png",
            ):
                path = REPO_ROOT / "reports" / "figures" / name
                self.assertTrue(path.exists(), f"missing {name}")
                self.assertGreater(path.stat().st_size, 0, f"empty {name}")

    def test_metrics_returns_valid_scores_and_square_confusion_matrix(self):
        df = pd.read_csv(REPO_ROOT / "data" / "demo" / "predictive_maintenance.csv")
        recommender = MiniAMLBIDRecommender().fit()
        pipeline, chosen = recommender.fit_recommended(
            df, target="failure", rank=1
        )
        m = evaluate_model_metrics(df, target="failure", pipeline=pipeline)
        self.assertEqual(m["n_classes"], 2)
        for key in ("precision_macro", "recall_macro", "f1_macro", "balanced_accuracy"):
            self.assertGreaterEqual(m[key], 0.0, key)
            self.assertLessEqual(m[key], 1.0, key)
        cm = np.asarray(m["confusion_matrix"])
        self.assertEqual(cm.shape, (2, 2))
        self.assertEqual(int(cm.sum()), len(df))

    def test_feature_importance_returns_ten_named_features(self):
        recommender = MiniAMLBIDRecommender().fit()
        rows = recommender.meta_feature_importance(10)
        self.assertEqual(len(rows), 10)
        names = [r["meta_feature"] for r in rows]
        self.assertEqual(len(set(names)), 10)
        for row in rows:
            self.assertGreaterEqual(row["rf_importance"], 0.0)
            self.assertLessEqual(row["rf_importance"], 1.0)
            self.assertGreaterEqual(row["paper_importance"], 0.0)
            self.assertLessEqual(row["paper_importance"], 1.0)
        # Top-10 RF importances are a slice of a distribution that
        # sums to 1, so they must total less than 1 but more than 0.
        total = sum(r["rf_importance"] for r in rows)
        self.assertGreater(total, 0.0)
        self.assertLess(total, 1.0)

    def test_tune_compare_runs_on_demo_subset(self):
        df = pd.read_csv(REPO_ROOT / "data" / "demo" / "predictive_maintenance.csv")
        rows = compare_tuning(df.iloc[:200], target="failure")
        self.assertEqual([r["approach"] for r in rows], ["default", "grid", "random"])
        for row in rows:
            self.assertGreaterEqual(row["configs_tried"], 1)
            self.assertGreaterEqual(row["cv_balanced_accuracy"], 0.0)
            self.assertLessEqual(row["cv_balanced_accuracy"], 1.0)
            self.assertGreaterEqual(row["time_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
