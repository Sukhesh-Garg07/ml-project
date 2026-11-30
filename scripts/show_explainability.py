"""Show the Chapter 7 explanations on demand (viva demo).

Prints, for one dataset (default: the synthetic predictive-maintenance
demo):
  1. the paper method's top-3 ranking, and
  2. the top-10 meta-features by importance (RandomForest meta-model and
     the mean of the five paper DecisionTrees), and
  3. the exact decision path the top model's paper DecisionTree takes
     for this dataset's meta-features — the "why was this model
     suggested?" answer for a single recommendation.

Uses sklearn's feature_importances_ and decision_path only — no
SHAP/LIME. Run from the repo root, for example:
    python scripts/show_explainability.py
    python scripts/show_explainability.py --csv data/processed/wine_clean.csv --target target --method paper
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.recommender import (
    META_FEATURES,
    MiniAMLBIDRecommender,
    extract_new_meta_features,
)


def describe_tree_path(recommender: MiniAMLBIDRecommender, model: str, meta_row: dict) -> list[str]:
    """Human-readable lines for the path one paper tree takes."""
    tree = recommender._paper_trees[model]
    x = np.array([meta_row[f] for f in META_FEATURES], dtype=float).reshape(1, -1)
    node_indicator = tree.decision_path(x)
    node_index = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]
    lines = []
    for node_id in node_index:
        if tree.tree_.children_left[node_id] == tree.tree_.children_right[node_id]:
            value = tree.tree_.value[node_id][0]
            lines.append(
                f"leaf: predicts class {int(np.argmax(value))} "
                f"(class counts {value.astype(int).tolist()})"
            )
            break
        feature = META_FEATURES[tree.tree_.feature[node_id]]
        threshold = tree.tree_.threshold[node_id]
        go_left = x[0, tree.tree_.feature[node_id]] <= threshold
        lines.append(
            f"{feature} = {x[0, tree.tree_.feature[node_id]]:.4f} "
            f"{'<= ' if go_left else '>  '}{threshold:.4f} "
            f"-> go {'left' if go_left else 'right'}"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Show recommender explanations for one dataset.")
    parser.add_argument("--csv", default="data/demo/predictive_maintenance.csv")
    parser.add_argument("--target", default="failure")
    parser.add_argument("--method", choices=["nearest", "metamodel", "paper"], default="paper")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    recommender = MiniAMLBIDRecommender().fit()
    ranking = recommender.recommend(df, target=args.target, top_k=3, method=args.method)
    top = ranking[0]["model"]
    print(f"\nTop 3 ({args.method} method):")
    for entry in ranking:
        print(f"  {entry['rank']}. {entry['model']} — expected balanced_accuracy {entry['expected_balanced_accuracy']:.4f}")

    print("\nTop 10 meta-features by importance (sklearn feature_importances_ only):")
    for row in recommender.meta_feature_importance(10):
        print(
            f"  {row['meta_feature']:<22} RF {row['rf_importance']:.4f}  "
            f"paper trees (mean) {row['paper_importance']:.4f}"
        )

    meta_row = extract_new_meta_features(df, target=args.target)
    print(f"\nWhy {top}? The paper DecisionTree path for this dataset:")
    for line in describe_tree_path(recommender, top, meta_row):
        print(f"  {line}")
    print("\nNote: a tree path shows which thresholds the model used, not that")
    print("those meta-features cause the classifier to perform well.")


if __name__ == "__main__":
    main()
