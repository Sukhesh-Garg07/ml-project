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
(c) paper meta-model -- the paper's own meta-model: one DecisionTree per
    candidate classifier, predicting whether that classifier is the
    top performer (1) or not (0) on a dataset like this one, with
    class_weight {1: 1, 0: 0.7} and criterion 'gini'. Rank by the
    predicted probability of being a top performer.

Deliberate limits (see README): defaults only unless --tune is used, no
1000-config search (tuning here is up to 20 random configs for the top pick
only, capped by the grid size), 5 candidate classifiers, and the knowledge base is the 15
datasets / 150 slices already in data/meta_dataset.csv +
data/benchmark_results.csv.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.benchmark import evaluate_slice_classifiers, get_candidate_classifiers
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
        # Paper meta-model: one DecisionTree per candidate model.
        self._paper_trees: Dict[str, DecisionTreeClassifier] = {}

    def fit(self) -> "MiniAMLBIDRecommender":
        """Load the knowledge base, fit the scaler and the meta-models."""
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
        # Paper meta-model (Garouani et al. 2022, "Meta-model" section):
        # for each candidate, a DecisionTree that predicts 1 when that
        # classifier is the best on a slice like this one, else 0.
        # class_weight {1: 1, 0: 0.7} and criterion 'gini' are the paper's
        # best configuration; the paper optimises recall of class 1.
        best = self.meta["best_model"].values
        for model in MODEL_NAMES:
            y_top = (best == model).astype(int)
            tree = DecisionTreeClassifier(
                criterion="gini",
                class_weight={1: 1, 0: 0.7},
                random_state=self.random_state,
            ).fit(X, y_top)
            self._paper_trees[model] = tree
        return self

    # -- internal helpers -------------------------------------------------
    def _nearest_ranking(
        self,
        meta_row: Dict[str, Any],
        top_k: int,
        n_neighbours: int = 5,
        distance: str = "euclidean",
    ) -> List[Dict[str, Any]]:
        """Rank models by mean balanced_accuracy on the nearest KB slices.

        distance: 'euclidean' (default, as before), 'manhattan', or
        'cosine' -- the paper notes different distance functions can be
        used to match a new dataset against the knowledge base. Cosine
        is computed on the standardised vectors.
        """
        vec = np.array([meta_row[f] for f in META_FEATURES], dtype=float).reshape(1, -1)
        scaled = self._scaler.transform(vec)
        if distance == "euclidean":
            dists = np.linalg.norm(self._kb_scaled - scaled, axis=1)
        elif distance == "manhattan":
            dists = np.abs(self._kb_scaled - scaled).sum(axis=1)
        elif distance == "cosine":
            kb_norm = np.linalg.norm(self._kb_scaled, axis=1)
            q_norm = float(np.linalg.norm(scaled))
            sim = (self._kb_scaled @ scaled[0]) / np.maximum(kb_norm * q_norm, 1e-12)
            dists = 1.0 - sim
        else:
            raise ValueError(
                f"unknown distance {distance!r}; use 'euclidean', 'manhattan' or 'cosine'"
            )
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

    def _paper_ranking(
        self, meta_row: Dict[str, Any], top_k: int
    ) -> List[Dict[str, Any]]:
        """Rank models by P(top performer) from the paper meta-model.

        Each candidate has its own DecisionTree (see fit). A tree trained
        on slices where its model was never the best has only class 0,
        so its probability of being a top performer is 0.
        """
        vec = np.array([meta_row[f] for f in META_FEATURES], dtype=float).reshape(1, -1)
        kb_mean = {
            m: float(self.scores[m].mean()) for m in MODEL_NAMES if m in self.scores.columns
        }
        probs: Dict[str, float] = {}
        for model, tree in self._paper_trees.items():
            proba = tree.predict_proba(vec)[0]
            classes = list(tree.classes_)
            probs[model] = float(proba[classes.index(1)]) if 1 in classes else 0.0
        order = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            {
                "rank": i + 1,
                "model": model,
                "expected_balanced_accuracy": round(kb_mean.get(model, 0.0), 4),
                "probability": round(prob, 4),
                "source": "paper-meta-model",
                "nearest_dataset": None,
            }
            for i, (model, prob) in enumerate(order)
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
        distance: str = "euclidean",
    ) -> List[Dict[str, Any]]:
        """Rank pipelines from an already-extracted meta-feature row."""
        if self.meta is None:
            self.fit()
        if method == "nearest":
            ranking = self._nearest_ranking(meta_row, top_k, distance=distance)
        elif method == "metamodel":
            ranking = self._metamodel_ranking(meta_row, top_k)
        elif method == "paper":
            ranking = self._paper_ranking(meta_row, top_k)
        else:
            raise ValueError(
                f"unknown method {method!r}; use 'nearest', 'metamodel' or 'paper'"
            )
        return self._attach_pipelines(ranking)

    def recommend(
        self,
        df: pd.DataFrame,
        target: str = "target",
        top_k: int = 3,
        method: str = "nearest",
        dataset_name: str = "new_dataset",
        distance: str = "euclidean",
    ) -> List[Dict[str, Any]]:
        """Recommend the top-k pipelines for a fresh dataframe.

        Extracts meta-features, then ranks without benchmarking any
        candidate on the new data. Returns a list of dicts with keys
        rank, model, expected_balanced_accuracy, probability (meta-model
        only), source, nearest_dataset, pipeline (a ready-to-fit sklearn
        Pipeline / estimator, defaults only).
        """
        meta_row = extract_new_meta_features(df, target=target, dataset_name=dataset_name)
        return self.recommend_from_meta_features(
            meta_row, top_k=top_k, method=method, distance=distance
        )

    def fit_recommended(
        self,
        df: pd.DataFrame,
        target: str = "target",
        rank: int = 1,
        method: str = "nearest",
        distance: str = "euclidean",
    ) -> Tuple[Any, Dict[str, Any]]:
        """Fit the rank-``rank`` recommended pipeline on the full new data."""
        ranking = self.recommend(
            df, target=target, top_k=max(rank, 1), method=method, distance=distance
        )
        chosen = ranking[rank - 1]
        prepared, _ = prepare_dataframe(df, target)
        X = prepared.drop(columns=[target]).values.astype(float)
        y = prepared[target].values.astype(int)
        pipeline = chosen["pipeline"]
        pipeline.fit(X, y)
        return pipeline, chosen

    def meta_feature_importance(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """Top meta-features by importance, from both meta-models.

        Uses sklearn's feature_importances_ only -- no SHAP/LIME. Two
        columns: the RandomForest meta-model's importance, and the mean
        importance across the five paper DecisionTrees (one per model).
        Both columns sum to 1 over all 23 features; the table is sorted
        by the RandomForest column. Fit the recommender first.
        """
        if self._meta_model is None:
            self.fit()
        rf = np.asarray(self._meta_model.feature_importances_, dtype=float)
        paper = np.mean(
            [tree.feature_importances_ for tree in self._paper_trees.values()],
            axis=0,
        )
        order = np.argsort(rf)[::-1][:top_n]
        return [
            {
                "meta_feature": META_FEATURES[i],
                "rf_importance": round(float(rf[i]), 4),
                "paper_importance": round(float(paper[i]), 4),
            }
            for i in order
        ]


def plot_meta_feature_importance(
    rows: List[Dict[str, Any]], path: Path | str
) -> Path:
    """Save a horizontal bar chart of the top meta-features."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [r["meta_feature"] for r in rows][::-1]
    rf_vals = [r["rf_importance"] for r in rows][::-1]
    paper_vals = [r["paper_importance"] for r in rows][::-1]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(y - 0.2, rf_vals, height=0.4, label="RandomForest meta-model")
    ax.barh(y + 0.2, paper_vals, height=0.4, label="Paper DecisionTrees (mean)")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("feature importance (sums to 1 over all 23 features)")
    ax.set_title("Which meta-features matter most to the meta-models?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Bounded tuning (the paper's "configuration" step, student-scale)
# ---------------------------------------------------------------------------

def _tuning_grid(model_name: str) -> Dict[str, List[Any]]:
    """Small search space for one candidate model.

    The paper searches 1000+ hyperparameter combinations per classifier.
    This is a 20-config version of the same idea: a few sensible values
    per hyperparameter, searched at random. Keys use the pipeline step
    names from src.benchmark.get_candidate_classifiers.
    """
    if model_name == "RandomForest":
        return {
            "n_estimators": [100, 200],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5],
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": [100, 200],
            "max_depth": [3, 6],
            "learning_rate": [0.05, 0.1, 0.2],
            "subsample": [0.8, 1.0],
        }
    if model_name == "KNN":
        return {
            "knn__n_neighbors": [3, 5, 7, 9],
            "knn__weights": ["uniform", "distance"],
        }
    if model_name == "LogisticRegression":
        return {"logreg__C": [0.1, 1.0, 10.0]}
    if model_name == "MLP":
        return {
            "mlp__hidden_layer_sizes": [(50,), (100,)],
            "mlp__alpha": [0.0001, 0.001],
        }
    return {}


def tune_top_pipeline(
    df: pd.DataFrame,
    target: str = "target",
    rank: int = 1,
    method: str = "nearest",
    n_iter: int = 20,
    exclude_dataset: Optional[str] = None,
    repo_root: Path | str = None,
    distance: str = "euclidean",
) -> Tuple[Any, Dict[str, Any], float]:
    """Tune only the top recommended pipeline, then fit it.

    Returns (fitted pipeline, chosen ranking entry, best 3-fold CV
    balanced_accuracy). Only the top pick is tuned -- tuning all five
    candidates would be a full AutoML search, which is what the
    recommender exists to avoid.
    """
    import math

    recommender = MiniAMLBIDRecommender(
        repo_root=repo_root, exclude_dataset=exclude_dataset
    ).fit()
    ranking = recommender.recommend(
        df, target=target, top_k=max(rank, 1), method=method, distance=distance
    )
    chosen = ranking[rank - 1]
    prepared, _ = prepare_dataframe(df, target)
    X = prepared.drop(columns=[target]).values.astype(float)
    y = prepared[target].values.astype(int)

    grid = _tuning_grid(chosen["model"])
    n_combos = math.prod(len(v) for v in grid.values()) if grid else 1
    search = RandomizedSearchCV(
        chosen["pipeline"],
        param_distributions=grid,
        n_iter=min(n_iter, n_combos),
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring="balanced_accuracy",
        random_state=42,
    )
    search.fit(X, y)
    tuned = dict(chosen)
    tuned["tuned_cv_balanced_accuracy"] = round(float(search.best_score_), 4)
    tuned["tuned_params"] = search.best_params_
    return search.best_estimator_, tuned, float(search.best_score_)


def compare_tuning(
    df: pd.DataFrame,
    target: str = "target",
    rank: int = 1,
    method: str = "nearest",
    n_iter: int = 20,
    exclude_dataset: Optional[str] = None,
    repo_root: Path | str = None,
    distance: str = "euclidean",
) -> List[Dict[str, Any]]:
    """Compare default vs grid search vs random search for the top pick.

    Lab Project 11 style, student-scale: all three use the same
    3-fold CV on the same data, and each row records the best CV
    balanced_accuracy, the number of configs tried, and the wall time.
    Grid search tries every combination in the small grid from
    _tuning_grid; random search tries n_iter of them. Returns one row
    per approach, in the order default, grid, random.
    """
    import math
    import time

    from sklearn.model_selection import GridSearchCV

    recommender = MiniAMLBIDRecommender(
        repo_root=repo_root, exclude_dataset=exclude_dataset
    ).fit()
    ranking = recommender.recommend(
        df, target=target, top_k=max(rank, 1), method=method, distance=distance
    )
    chosen = ranking[rank - 1]
    prepared, _ = prepare_dataframe(df, target)
    X = prepared.drop(columns=[target]).values.astype(float)
    y = prepared[target].values.astype(int)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid = _tuning_grid(chosen["model"])
    n_combos = math.prod(len(v) for v in grid.values()) if grid else 1

    rows: List[Dict[str, Any]] = []

    # 1. Defaults: one 3-fold CV of the pipeline exactly as recommended.
    start = time.perf_counter()
    default_score = float(
        np.mean(
            cross_val_score(
                chosen["pipeline"], X, y, cv=cv, scoring="balanced_accuracy"
            )
        )
    )
    rows.append(
        {
            "approach": "default",
            "model": chosen["model"],
            "configs_tried": 1,
            "cv_balanced_accuracy": round(default_score, 4),
            "time_s": round(time.perf_counter() - start, 2),
            "best_params": {},
        }
    )

    # 2. Grid search: every combination in the small grid.
    start = time.perf_counter()
    grid_search = GridSearchCV(
        chosen["pipeline"], param_grid=grid, cv=cv, scoring="balanced_accuracy"
    )
    grid_search.fit(X, y)
    rows.append(
        {
            "approach": "grid",
            "model": chosen["model"],
            "configs_tried": int(n_combos),
            "cv_balanced_accuracy": round(float(grid_search.best_score_), 4),
            "time_s": round(time.perf_counter() - start, 2),
            "best_params": grid_search.best_params_,
        }
    )

    # 3. Random search: n_iter samples from the same grid.
    start = time.perf_counter()
    random_search = RandomizedSearchCV(
        chosen["pipeline"],
        param_distributions=grid,
        n_iter=min(n_iter, n_combos),
        cv=cv,
        scoring="balanced_accuracy",
        random_state=42,
    )
    random_search.fit(X, y)
    rows.append(
        {
            "approach": "random",
            "model": chosen["model"],
            "configs_tried": int(min(n_iter, n_combos)),
            "cv_balanced_accuracy": round(float(random_search.best_score_), 4),
            "time_s": round(time.perf_counter() - start, 2),
            "best_params": random_search.best_params_,
        }
    )
    return rows


# ---------------------------------------------------------------------------
# Knowledge-base enrichment (paper: the KB grows with each new dataset)
# ---------------------------------------------------------------------------

def add_to_knowledge_base(
    df: pd.DataFrame,
    target: str = "target",
    dataset_name: str = "new_dataset",
    repo_root: Path | str = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Benchmark a new dataset and append it to the knowledge base.

    Runs the 5 candidates on the new data (5-fold CV, same as
    src.benchmark), extracts its meta-features, and appends one row to
    data/meta_dataset.csv and five rows to data/benchmark_results.csv.
    Only meta-features and scores are stored, never the raw data --
    the paper's confidentiality point.

    Raises ValueError if dataset_name is already in the knowledge base.
    Returns (meta_row, winner_record).
    """
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    meta, _ = load_knowledge_base(root)
    if dataset_name in set(meta["dataset_name"].unique()):
        raise ValueError(
            f"dataset {dataset_name!r} is already in the knowledge base"
        )
    prepared, categorical_ratio = prepare_dataframe(df, target)
    meta_row = extract_meta_features_for_slice(
        df_slice=prepared,
        dataset_name=dataset_name,
        slice_id="full",
        target_col=target,
        categorical_ratio=categorical_ratio,
    )
    eval_records, winner = evaluate_slice_classifiers(
        df_slice=prepared,
        dataset_name=dataset_name,
        slice_id="full",
        target_col=target,
    )
    meta_row["best_model"] = winner["best_model"]
    meta_row["best_balanced_accuracy"] = winner["best_balanced_accuracy"]

    meta_path = root / "data" / "meta_dataset.csv"
    bench_path = root / "data" / "benchmark_results.csv"
    old_meta = pd.read_csv(meta_path)
    new_meta = pd.DataFrame([meta_row])[list(old_meta.columns)]
    pd.concat([old_meta, new_meta], ignore_index=True).to_csv(meta_path, index=False)
    old_bench = pd.read_csv(bench_path)
    new_bench = pd.DataFrame(eval_records)[list(old_bench.columns)]
    pd.concat([old_bench, new_bench], ignore_index=True).to_csv(bench_path, index=False)
    return meta_row, winner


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
from src.recommender import prepare_dataframe


def build_pipeline():
    """Rebuild the recommended pipeline (defaults only)."""
    return get_candidate_classifiers(random_state=42)["{model}"]


def main():
    parser = argparse.ArgumentParser(description="Run the recommended pipeline.")
    parser.add_argument("--csv", required=True, help="CSV file with a target column.")
    parser.add_argument("--target", default="target")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    # Same preparation as the recommender: median/mode imputation and
    # ordinal encoding, so categorical columns work too.
    prepared, _ = prepare_dataframe(df, args.target)
    X = prepared.drop(columns=[args.target]).values.astype(float)
    y = prepared[args.target].values.astype(int)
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
