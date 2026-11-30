"""Tests for the mini-AMLBID recommender (src/recommender.py).

Same style as tests/test_pipeline.py (unittest).
"""

import os
import py_compile
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from src.recommender import (
    META_FEATURES,
    MiniAMLBIDRecommender,
    add_to_knowledge_base,
    export_pipeline,
    extract_new_meta_features,
    tune_top_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _iris_df():
    X, y = load_iris(return_X_y=True)
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(4)])
    df["target"] = y
    return df


class TestRecommender(unittest.TestCase):
    def test_meta_feature_extraction_on_iris_slice(self):
        meta = extract_new_meta_features(_iris_df().iloc[:90], target="target")
        for feature in META_FEATURES:
            self.assertIn(feature, meta, f"Missing meta-feature: {feature}")
            value = meta[feature]
            self.assertFalse(
                isinstance(value, float) and np.isnan(value),
                f"NaN in meta-feature {feature}",
            )
        self.assertEqual(meta["n_instances"], 90)
        self.assertEqual(meta["n_features"], 4)
        self.assertEqual(meta["n_classes"], 2)

    def test_recommend_returns_ranked_fittable_pipelines(self):
        df = pd.read_csv(REPO_ROOT / "data" / "processed" / "wine_clean.csv")
        recommender = MiniAMLBIDRecommender(exclude_dataset="wine").fit()
        ranking = recommender.recommend(df, target="target", top_k=3, method="nearest")
        self.assertEqual(len(ranking), 3)
        self.assertEqual([r["rank"] for r in ranking], [1, 2, 3])
        scores = [r["expected_balanced_accuracy"] for r in ranking]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for entry in ranking:
            self.assertIn(entry["model"], {"RandomForest", "XGBoost", "KNN", "LogisticRegression", "MLP"})
            self.assertGreaterEqual(entry["expected_balanced_accuracy"], 0.0)
            self.assertLessEqual(entry["expected_balanced_accuracy"], 1.0)
            # Pipeline must be fittable on the new data.
            X = df.drop(columns=["target"]).values.astype(float)
            y = df["target"].values.astype(int)
            fitted = entry["pipeline"].fit(X, y)
            self.assertEqual(len(fitted.predict(X)), len(X))

    def test_metamodel_strategy_returns_top3(self):
        df = pd.read_csv(REPO_ROOT / "data" / "processed" / "wine_clean.csv")
        recommender = MiniAMLBIDRecommender(exclude_dataset="wine").fit()
        ranking = recommender.recommend(df, target="target", top_k=3, method="metamodel")
        self.assertEqual(len(ranking), 3)
        for entry in ranking:
            self.assertIsNotNone(entry["probability"])
            self.assertGreaterEqual(entry["probability"], 0.0)
            self.assertLessEqual(entry["probability"], 1.0)

    def test_exported_pipeline_compiles_and_names_model(self):
        df = pd.read_csv(REPO_ROOT / "data" / "processed" / "wine_clean.csv")
        recommender = MiniAMLBIDRecommender(exclude_dataset="wine").fit()
        pipeline, chosen = recommender.fit_recommended(df, target="target", rank=1)
        out = Path("data/test_tmp/recommended_pipeline.py")
        export_pipeline(
            pipeline,
            out,
            model_name=chosen["model"],
            expected_balanced_accuracy=chosen["expected_balanced_accuracy"],
        )
        py_compile.compile(str(out), doraise=True)
        text = out.read_text()
        self.assertIn(chosen["model"], text)
        self.assertIn("build_pipeline", text)

    def test_paper_method_returns_ranked_top3(self):
        df = pd.read_csv(REPO_ROOT / "data" / "processed" / "wine_clean.csv")
        recommender = MiniAMLBIDRecommender(exclude_dataset="wine").fit()
        ranking = recommender.recommend(df, target="target", top_k=3, method="paper")
        self.assertEqual(len(ranking), 3)
        self.assertEqual([r["rank"] for r in ranking], [1, 2, 3])
        probs = [r["probability"] for r in ranking]
        for prob in probs:
            self.assertIsNotNone(prob)
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)
        # Ranked by P(top performer), highest first.
        self.assertEqual(probs, sorted(probs, reverse=True))
        for entry in ranking:
            self.assertEqual(entry["source"], "paper-meta-model")

    def test_distance_options_run_and_return_valid_rankings(self):
        df = pd.read_csv(REPO_ROOT / "data" / "processed" / "wine_clean.csv")
        recommender = MiniAMLBIDRecommender(exclude_dataset="wine").fit()
        for distance in ("euclidean", "manhattan", "cosine"):
            ranking = recommender.recommend(
                df, target="target", top_k=3, method="nearest", distance=distance
            )
            self.assertEqual(len(ranking), 3)
            scores = [r["expected_balanced_accuracy"] for r in ranking]
            self.assertEqual(scores, sorted(scores, reverse=True))
        with self.assertRaises(ValueError):
            recommender.recommend(
                df, target="target", top_k=3, method="nearest", distance="bogus"
            )

    def test_tune_returns_fitted_pipeline_with_cv_score(self):
        df = pd.read_csv(REPO_ROOT / "data" / "processed" / "wine_clean.csv")
        pipeline, chosen, cv_score = tune_top_pipeline(
            df, target="target", n_iter=5, exclude_dataset="wine"
        )
        self.assertGreaterEqual(cv_score, 0.0)
        self.assertLessEqual(cv_score, 1.0)
        self.assertIn("tuned_params", chosen)
        X = df.drop(columns=["target"]).values.astype(float)
        y = df["target"].values.astype(int)
        self.assertEqual(len(pipeline.predict(X)), len(X))

    def test_exported_pipeline_works_on_categorical_data(self):
        # The demo data with a categorical column added: the old export
        # script broke here with .astype(float) on the raw CSV.
        demo = pd.read_csv(REPO_ROOT / "data" / "demo" / "predictive_maintenance.csv")
        demo["shift"] = ["day" if i % 2 == 0 else "night" for i in range(len(demo))]
        tmp = Path("data/test_tmp")
        tmp.mkdir(parents=True, exist_ok=True)
        csv_path = tmp / "cat_demo.csv"
        demo.to_csv(csv_path, index=False)
        recommender = MiniAMLBIDRecommender().fit()
        pipeline, chosen = recommender.fit_recommended(demo, target="failure", rank=1)
        out = tmp / "recommended_pipeline.py"
        export_pipeline(
            pipeline,
            out,
            model_name=chosen["model"],
            expected_balanced_accuracy=chosen["expected_balanced_accuracy"],
        )
        run = subprocess.run(
            [sys.executable, str(out), "--csv", str(csv_path), "--target", "failure"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
            # The exported script imports src.*; it is normally run from
            # the repo root, where it lives. Here it lives in data/test_tmp,
            # so point Python at the repo root explicitly.
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("balanced_accuracy", run.stdout)

    def test_add_to_kb_refuses_existing_dataset(self):
        df = pd.read_csv(REPO_ROOT / "data" / "processed" / "wine_clean.csv")
        with self.assertRaises(ValueError):
            add_to_knowledge_base(df, target="target", dataset_name="wine")

    def test_add_to_kb_appends_new_dataset(self):
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "data").mkdir()
            for name in ("meta_dataset.csv", "benchmark_results.csv"):
                shutil.copy(REPO_ROOT / "data" / name, root / "data" / name)
            df = pd.read_csv(REPO_ROOT / "data" / "processed" / "wine_clean.csv")
            meta_row, winner = add_to_knowledge_base(
                df, target="target", dataset_name="wine_copy", repo_root=root
            )
            self.assertEqual(meta_row["dataset_name"], "wine_copy")
            self.assertIn(winner["best_model"], {"RandomForest", "XGBoost", "KNN", "LogisticRegression", "MLP"})
            meta = pd.read_csv(root / "data" / "meta_dataset.csv")
            bench = pd.read_csv(root / "data" / "benchmark_results.csv")
            self.assertEqual(len(meta), 151)
            self.assertEqual(len(bench[bench["dataset_name"] == "wine_copy"]), 5)
            with self.assertRaises(ValueError):
                add_to_knowledge_base(
                    df, target="target", dataset_name="wine_copy", repo_root=root
                )

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(Path("data/test_tmp"), ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
