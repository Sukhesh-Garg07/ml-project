"""Mini-AMLBID recommender.

A small, 3rd-year-level implementation of the meta-learning AutoML idea
in Garouani et al. (2022), "Using meta-learning for automated algorithms
selection and configuration" (J Big Data, doi:10.1186/s40537-022-00612-4).

Idea (from the paper): keep a meta-knowledge base of
``(dataset meta-features -> best pipeline + performance)`` and, for a
NEW dataset, recommend a ranked list of pipelines in near-O(1) time
*without* running every candidate pipeline on it first.

Two recommendation strategies, both in the paper:
(a) nearest-neighbour in standardised meta-feature space -- find the most
    similar dataset slices in the knowledge base and rank pipelines by
    their recorded balanced_accuracy (the paper's distance matching);
(b) meta-model -- a RandomForest trained on meta-features -> best_model,
    returning the top models by predicted probability.

Deliberate limits (see README): defaults only, no hyperparameter search,
5 candidate classifiers, and the knowledge base is the 15 datasets /
150 slices already in data/meta_dataset.csv + data/benchmark_results.csv.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.benchmark import get_candidate_classifiers
from src.meta_features import extract_meta_features_for_slice

# The 23 meta-features in data/meta_dataset.csv (see README section 5).
META_FEATURES: List[str] = [
    "n_instances",
    "n_features",
    "ratio_n_d",
    "n_classes",
    "categorical_ratio",
    "class_imbalance_ratio",
    "mean_skewness",
    "var_skewness",
    "std_skewness",
    "mean_kurtosis",
    "var_kurtosis",
    "std_kurtosis",
    "mean_correlation",
    "var_correlation",
    "mean_abs_correlation",
    "class_entropy",
    "mean_mutual_info",
    "var_mutual_info",
    "max_mutual_info",
    "score_1nn",
    "score_decision_stump",
    "pymfe_one_nn",
    "pymfe_decision_stump",
]

MODEL_NAMES: List[str] = [
    "RandomForest",
    "XGBoost",
    "KNN",
    "LogisticRegression",
    "MLP",
]


def default_repo_root() -> Path:
    """Repo root (the parent of the src/ directory)."""
    return Path(__file__).resolve().parents[1]


def prepare_dataframe(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, float]:
    """Return a numeric, NaN-free copy of ``df`` and its categorical ratio.

    Mirrors the repo's preprocessing in spirit, at a small scale: numeric
    columns are median-imputed, categorical columns are mode-imputed and
    ordinal-encoded, and the target is integer-encoded. The returned frame
    has the same columns as the input, all numeric, plus the target as int.
    """
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not in dataframe")
    df = df.copy()
    feature_cols = [c for c in df.columns if c != target]
    categorical_cols = [
        c
        for c in feature_cols
        if not pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical_ratio = len(categorical_cols) / max(len(feature_cols), 1)

    for col in feature_cols:
        if col in categorical_cols:
            mode = df[col].mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else "missing"
            df[col] = df[col].fillna(fill)
            df[col] = pd.Categorical(df[col]).codes.astype(float)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())
    # Target: integer-encode if it is not already integer.
    if not pd.api.types.is_integer_dtype(df[target]):
        df[target] = pd.Categorical(df[target]).codes.astype(int)
    df[target] = df[target].astype(int)
    return df, float(categorical_ratio)


def extract_new_meta_features(
    df: pd.DataFrame,
    target: str = "target",
    dataset_name: str = "new_dataset",
) -> Dict[str, Any]:
    """Extract the 23 meta-features for a fresh dataframe.

    Thin wrapper around src.meta_features.extract_meta_features_for_slice:
    it prepares the frame first (numeric / categorical handling) and then
    reuses the existing extractor, so the features are measured the same
    way as in the knowledge base.
    """
    prepared, categorical_ratio = prepare_dataframe(df, target)
    return extract_meta_features_for_slice(
        df_slice=prepared,
        dataset_name=dataset_name,
        slice_id="full",
        target_col=target,
        categorical_ratio=categorical_ratio,
    )


def load_knowledge_base(
    repo_root: Path | str = None,
    exclude_dataset: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load (meta_dataset, benchmark_scores) from the repo.

    Returns the meta-dataset (one row per dataset slice) and a score
    table with one row per (dataset_name, slice_id) and one column per
    candidate model holding its balanced_accuracy. ``exclude_dataset``
    drops one dataset entirely -- essential for an honest demo
    (leave-one-dataset-out).
    """
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    meta = pd.read_csv(root / "data" / "meta_dataset.csv")
    bench = pd.read_csv(root / "data" / "benchmark_results.csv")
    if exclude_dataset is not None:
        meta = meta[meta["dataset_name"] != exclude_dataset].reset_index(drop=True)
        bench = bench[bench["dataset_name"] != exclude_dataset].reset_index(drop=True)
    scores = bench.pivot_table(
        index=["dataset_name", "slice_id"],
        columns="model_name",
        values="balanced_accuracy_mean",
    )
    # Keep a stable column order (the 5 candidates).
    scores = scores.reindex(columns=[m for m in MODEL_NAMES if m in scores.columns])
    return meta, scores


class MiniAMLBIDRecommender:
    """Rank candidate pipelines for a new dataset from the knowledge base.

    Fit once on the knowledge base; ``recommend`` then runs in near-O(1)
    time -- it only extracts meta-features for the new dataset and looks
    the answer up, it never benchmarks the candidates on the new data.
    """

    def __init__(
        self,
        repo_root: Path | str = None,
        exclude_dataset: Optional[str] = None,
        random_state: int = 42,
    ):
        self.repo_root = Path(repo_root) if repo_root is not None else default_repo_root()
        self.exclude_dataset = exclude_dataset
        self.random_state = random_state
        self.meta: Optional[pd.DataFrame] = None
        self.scores: Optional[pd.DataFrame] = None
        self._scaler: Optional[StandardScaler] = None
        self._kb_scaled: Optional[np.ndarray] = None
        self._meta_model: Optional[RandomForestClassifier] = None
        self._majority_model: Optional[str] = None

    def fit(self) -> "MiniAMLBIDRecommender":
        """Load the knowledge base, fit the scaler and the meta-model."""
        self.meta, self.scores = load_knowledge_base(
            self.repo_root, exclude_dataset=self.exclude_dataset
        )
        X = self.meta[META_FEATURES].values.astype(float)
        self._scaler = StandardScaler().fit(X)
        self._kb_scaled = self._scaler.transform(X)
        self._meta_model = RandomForestClassifier(
            n_estimators=200, random_state=self.random_state
        ).fit(X, self.meta["best_model"].values)
        self._majority_model = str(self.meta["best_model"].mode().iloc[0])
        return self

    # -- internal helpers -------------------------------------------------
    def _nearest_ranking(
        self, meta_row: Dict[str, Any], top_k: int, n_neighbours: int = 5
    ) -> List[Dict[str, Any]]:
        """Rank models by mean balanced_accuracy on the nearest KB slices."""
        vec = np.array([meta_row[f] for f in META_FEATURES], dtype=float).reshape(1, -1)
        scaled = self._scaler.transform(vec)
        dists = np.linalg.norm(self._kb_scaled - scaled, axis=1)
        nearest_idx = np.argsort(dists)[:n_neighbours]
        nearest = self.meta.iloc[nearest_idx]
        # Mean score per model over the nearest slices (from benchmark_results).
        means: Dict[str, float] = {}
        for model in MODEL_NAMES:
            vals = []
            for _, row in nearest.iterrows():
                key = (row["dataset_name"], row["slice_id"])
                if key in self.scores.index and model in self.scores.columns:
                    vals.append(float(self.scores.loc[key, model]))
            means[model] = float(np.mean(vals)) if vals else 0.0
        ranked = sorted(means.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            {
                "rank": i + 1,
                "model": model,
                "expected_balanced_accuracy": round(score, 4),
                "probability": None,
                "source": "nearest-neighbour",
                "nearest_dataset": str(nearest.iloc[0]["dataset_name"]),
            }
            for i, (model, score) in enumerate(ranked)
        ]

    def _metamodel_ranking(
        self, meta_row: Dict[str, Any], top_k: int
    ) -> List[Dict[str, Any]]:
        """Rank models by the meta-model's predicted probability."""
        vec = np.array([meta_row[f] for f in META_FEATURES], dtype=float).reshape(1, -1)
        proba = self._meta_model.predict_proba(vec)[0]
        classes = list(self._meta_model.classes_)
        # Expected score = mean balanced_accuracy of that model in the KB.
        kb_mean = {
            m: float(self.scores[m].mean()) for m in MODEL_NAMES if m in self.scores.columns
        }
        order = np.argsort(proba)[::-1][:top_k]
        return [
            {
                "rank": i + 1,
                "model": str(classes[j]),
                "expected_balanced_accuracy": round(kb_mean.get(str(classes[j]), 0.0), 4),
                "probability": round(float(proba[j]), 4),
                "source": "meta-model",
                "nearest_dataset": None,
            }
            for i, j in enumerate(order)
        ]

    def _attach_pipelines(
        self, ranking: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        candidates = get_candidate_classifiers(random_state=self.random_state)
        for entry in ranking:
            entry["pipeline"] = candidates[entry["model"]]
        return ranking

    # -- public API -------------------------------------------------------
    def recommend_from_meta_features(
        self,
        meta_row: Dict[str, Any],
        top_k: int = 3,
        method: str = "nearest",
    ) -> List[Dict[str, Any]]:
        """Rank pipelines from an already-extracted meta-feature row."""
        if self.meta is None:
            self.fit()
        if method == "nearest":
            ranking = self._nearest_ranking(meta_row, top_k)
        elif method == "metamodel":
            ranking = self._metamodel_ranking(meta_row, top_k)
        else:
            raise ValueError(f"unknown method {method!r}; use 'nearest' or 'metamodel'")
        return self._attach_pipelines(ranking)

    def recommend(
        self,
        df: pd.DataFrame,
        target: str = "target",
        top_k: int = 3,
        method: str = "nearest",
        dataset_name: str = "new_dataset",
    ) -> List[Dict[str, Any]]:
        """Recommend the top-k pipelines for a fresh dataframe.

        Extracts meta-features, then ranks without benchmarking any
        candidate on the new data. Returns a list of dicts with keys
        rank, model, expected_balanced_accuracy, probability (meta-model
        only), source, nearest_dataset, pipeline (a ready-to-fit sklearn
        Pipeline / estimator, defaults only).
        """
        meta_row = extract_new_meta_features(df, target=target, dataset_name=dataset_name)
        return self.recommend_from_meta_features(meta_row, top_k=top_k, method=method)

    def fit_recommended(
        self,
        df: pd.DataFrame,
        target: str = "target",
        rank: int = 1,
        method: str = "nearest",
    ) -> Tuple[Any, Dict[str, Any]]:
        """Fit the rank-``rank`` recommended pipeline on the full new data."""
        ranking = self.recommend(df, target=target, top_k=max(rank, 1), method=method)
        chosen = ranking[rank - 1]
        prepared, _ = prepare_dataframe(df, target)
        X = prepared.drop(columns=[target]).values.astype(float)
        y = prepared[target].values.astype(int)
        pipeline = chosen["pipeline"]
        pipeline.fit(X, y)
        return pipeline, chosen


# ---------------------------------------------------------------------------
# Pipeline export (the paper's "Script 2" idea, simplified)
# ---------------------------------------------------------------------------

_EXPORT_TEMPLATE = '''"""Recommended pipeline (exported by the mini-AMLBID recommender).

Model: {model}
Expected balanced_accuracy (from the knowledge base): {expected:.4f}

Usage:
    python {filename} --csv path/to/data.csv --target target
"""

import argparse

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.benchmark import get_candidate_classifiers


def build_pipeline():
    """Rebuild the recommended pipeline (defaults only)."""
    return get_candidate_classifiers(random_state=42)["{model}"]


def main():
    parser = argparse.ArgumentParser(description="Run the recommended pipeline.")
    parser.add_argument("--csv", required=True, help="CSV file with a target column.")
    parser.add_argument("--target", default="target")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    X = df.drop(columns=[args.target]).values.astype(float)
    y = df[args.target].values.astype(int)
    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="balanced_accuracy")
    print(f"Model: {model}")
    print(f"balanced_accuracy (5-fold CV): {{scores.mean():.4f}} +/- {{scores.std():.4f}}")


if __name__ == "__main__":
    main()
'''


def export_pipeline(
    pipeline: Any,
    path: Path | str,
    model_name: str,
    expected_balanced_accuracy: float,
    csv_path: Optional[str] = None,
) -> Path:
    """Write a standalone, runnable ``recommended_pipeline.py``.

    The file rebuilds the chosen pipeline from ``src.benchmark`` (same
    defaults as the recommender used), fits it on a CSV path given on
    the command line, and prints 5-fold CV balanced_accuracy. It is
    generated from a template string, so no pipeline object is pickled.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _EXPORT_TEMPLATE.format(
        model=model_name,
        expected=expected_balanced_accuracy,
        filename=path.name,
    )
    path.write_text(text)
    return path


def recommend_for_dataframe(
    df: pd.DataFrame,
    target: str = "target",
    top_k: int = 3,
    method: str = "nearest",
    exclude_dataset: Optional[str] = None,
    repo_root: Path | str = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Convenience helper: fit a recommender and recommend, timing it."""
    recommender = MiniAMLBIDRecommender(
        repo_root=repo_root, exclude_dataset=exclude_dataset
    ).fit()
    start = time.perf_counter()
    ranking = recommender.recommend(df, target=target, top_k=top_k, method=method)
    elapsed = time.perf_counter() - start
    return ranking, elapsed
