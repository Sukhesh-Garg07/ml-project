"""Leave-one-dataset-out (LODO) evaluation of the mini-AMLBID recommender.

This is the file the Technical Methodology Report (section 8.4) refers to
as ``src/evaluate_meta_model.py`` -- here named for what it evaluates:
the recommender, not just the meta-model.

For each dataset in the knowledge base, in turn:
  * train the recommender (all three strategies) on the other 14 datasets only,
  * recommend top-k pipelines for each of the held-out dataset's 10 slices
    using only that slice's already-extracted meta-features (no
    re-benchmarking -- the ground-truth scores come from
    data/benchmark_results.csv),
  * compare the recommendation with the empirical best pipeline for
    that slice.

Metrics (per strategy, plus two baselines):
  * top-1 accuracy -- recommended model == empirical best model
  * top-3 hit rate -- empirical best model is in the recommended top 3
  * mean regret -- best achievable balanced_accuracy minus the
    recommended pipeline's balanced_accuracy, averaged over slices
  * mean recommend time (seconds per slice)
  * mean_class1_recall -- for the paper meta-model only: for each
    candidate, recall of class 1 ("this model is a top performer"),
    averaged over the 5 candidates. The paper optimises this recall.

Baselines: majority-class (most frequent best_model in the training KB)
and random (uniform random pick, seeded).

Run:
    python -m src.evaluate_recommender
    python -m src.evaluate_recommender --output reports/recommender_evaluation.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.recommender import (
    META_FEATURES,
    MODEL_NAMES,
    MiniAMLBIDRecommender,
    load_knowledge_base,
)


def _slice_scores(scores: pd.DataFrame) -> Dict[tuple, Dict[str, float]]:
    """Map (dataset_name, slice_id) -> {model: balanced_accuracy}."""
    out: Dict[tuple, Dict[str, float]] = {}
    for key, row in scores.iterrows():
        out[key] = {m: float(row[m]) for m in MODEL_NAMES if m in scores.columns}
    return out


def evaluate_lodo(
    repo_root: Path | str = None, top_k: int = 3, random_state: int = 42
) -> pd.DataFrame:
    """Run LODO evaluation; return one row per method/baseline."""
    summary, _ = _evaluate_lodo_detailed(
        repo_root=repo_root, top_k=top_k, random_state=random_state
    )
    return summary


def evaluate_lodo_per_dataset(
    repo_root: Path | str = None, top_k: int = 3, random_state: int = 42
) -> pd.DataFrame:
    """Run LODO evaluation; return one row per held-out dataset and method."""
    _, per_dataset = _evaluate_lodo_detailed(
        repo_root=repo_root, top_k=top_k, random_state=random_state
    )
    return per_dataset


def _evaluate_lodo_detailed(
    repo_root: Path | str = None, top_k: int = 3, random_state: int = 42
) -> tuple:
    """Run LODO once; return (summary DataFrame, per-dataset DataFrame)."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    meta, scores = load_knowledge_base(root)
    score_map = _slice_scores(scores)
    datasets = sorted(meta["dataset_name"].unique())
    rng = np.random.default_rng(random_state)

    # Accumulators: method -> {top1_hits, top3_hits, regret_sum, time_sum, n}
    methods = ["nearest", "metamodel", "paper", "majority", "random"]
    acc = {
        m: {"top1": 0, "top3": 0, "regret": 0.0, "time": 0.0, "n": 0}
        for m in methods
    }
    # Paper meta-model class-1 recall: per model, true positives / false
    # negatives of "this model is the top performer on this slice".
    class1 = {m: {"tp": 0, "fn": 0} for m in MODEL_NAMES}
    per_ds: Dict[str, Dict[str, dict]] = {
        d: {m: {"top1": 0, "top3": 0, "regret": 0.0, "n": 0} for m in methods}
        for d in datasets
    }

    for held_out in datasets:
        train_meta = meta[meta["dataset_name"] != held_out]
        majority = str(train_meta["best_model"].mode().iloc[0])
        recommender = MiniAMLBIDRecommender(repo_root=root, exclude_dataset=held_out).fit()
        held_slices = meta[meta["dataset_name"] == held_out]
        for _, row in held_slices.iterrows():
            meta_row = {f: row[f] for f in META_FEATURES}
            key = (row["dataset_name"], row["slice_id"])
            truth = score_map[key]
            best_model = max(truth, key=truth.get)
            best_score = truth[best_model]
            vec = np.array([meta_row[f] for f in META_FEATURES], dtype=float).reshape(1, -1)

            for method in ("nearest", "metamodel", "paper"):
                start = time.perf_counter()
                ranking = recommender.recommend_from_meta_features(
                    meta_row, top_k=top_k, method=method
                )
                elapsed = time.perf_counter() - start
                top1 = ranking[0]["model"]
                top_models = [r["model"] for r in ranking]
                acc[method]["top1"] += int(top1 == best_model)
                acc[method]["top3"] += int(best_model in top_models)
                acc[method]["regret"] += best_score - truth[top1]
                acc[method]["time"] += elapsed
                acc[method]["n"] += 1
                per_ds[held_out][method]["top1"] += int(top1 == best_model)
                per_ds[held_out][method]["top3"] += int(best_model in top_models)
                per_ds[held_out][method]["regret"] += best_score - truth[top1]
                per_ds[held_out][method]["n"] += 1

            # Class-1 recall for the paper meta-model's per-model trees.
            for model, tree in recommender._paper_trees.items():
                is_top = int(best_model == model)
                if is_top:
                    pred_top = int(tree.predict(vec)[0] == 1)
                    class1[model]["tp"] += pred_top
                    class1[model]["fn"] += 1 - pred_top

            for method, pick in (
                ("majority", majority),
                ("random", str(rng.choice(MODEL_NAMES))),
            ):
                acc[method]["top1"] += int(pick == best_model)
                acc[method]["top3"] += int(pick == best_model)
                acc[method]["regret"] += best_score - truth[pick]
                acc[method]["n"] += 1
                per_ds[held_out][method]["top1"] += int(pick == best_model)
                per_ds[held_out][method]["top3"] += int(pick == best_model)
                per_ds[held_out][method]["regret"] += best_score - truth[pick]
                per_ds[held_out][method]["n"] += 1

    recalls = []
    for model in MODEL_NAMES:
        denom = class1[model]["tp"] + class1[model]["fn"]
        recalls.append(class1[model]["tp"] / denom if denom else 0.0)
    mean_class1_recall = round(float(np.mean(recalls)), 4) if recalls else 0.0

    rows: List[Dict[str, float]] = []
    for method in methods:
        a = acc[method]
        n = max(a["n"], 1)
        rows.append(
            {
                "method": method,
                "n_slices": a["n"],
                "top1_accuracy": round(a["top1"] / n, 4),
                "top3_hit_rate": round(a["top3"] / n, 4),
                "mean_regret": round(a["regret"] / n, 4),
                "mean_recommend_time_s": round(a["time"] / n, 4) if a["time"] else 0.0,
                "mean_class1_recall": mean_class1_recall if method == "paper" else float("nan"),
            }
        )
    per_rows: List[Dict[str, float]] = []
    for dataset in datasets:
        for method in methods:
            a = per_ds[dataset][method]
            n = max(a["n"], 1)
            per_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "n_slices": a["n"],
                    "top1_accuracy": round(a["top1"] / n, 4),
                    "top3_hit_rate": round(a["top3"] / n, 4),
                    "mean_regret": round(a["regret"] / n, 4),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(per_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="LODO evaluation of the recommender.")
    parser.add_argument(
        "--output",
        type=str,
        default="reports/recommender_evaluation.csv",
        help="Where to write the results CSV.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--per-dataset-output",
        type=str,
        default="reports/recommender_evaluation_per_dataset.csv",
        help="Where to write the per-dataset breakdown CSV.",
    )
    args = parser.parse_args()

    results, per_dataset = _evaluate_lodo_detailed(top_k=args.top_k)
    print(results.to_string(index=False))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    print(f"\nSaved to {out}")
    per_out = Path(args.per_dataset_output)
    per_out.parent.mkdir(parents=True, exist_ok=True)
    per_dataset.to_csv(per_out, index=False)
    print(f"Saved to {per_out}")


if __name__ == "__main__":
    main()
