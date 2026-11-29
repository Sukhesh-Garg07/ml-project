"""Leave-one-dataset-out (LODO) evaluation of the mini-AMLBID recommender.

This is the file the Technical Methodology Report (section 8.4) refers to
as ``src/evaluate_meta_model.py`` -- here named for what it evaluates:
the recommender, not just the meta-model.

For each dataset in the knowledge base, in turn:
  * train the recommender (both strategies) on the other 14 datasets only,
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
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    meta, scores = load_knowledge_base(root)
    score_map = _slice_scores(scores)
    datasets = sorted(meta["dataset_name"].unique())
    rng = np.random.default_rng(random_state)

    # Accumulators: method -> {top1_hits, top3_hits, regret_sum, time_sum, n}
    methods = ["nearest", "metamodel", "majority", "random"]
    acc = {m: {"top1": 0, "top3": 0, "regret": 0.0, "time": 0.0, "n": 0} for m in methods}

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

            for method in ("nearest", "metamodel"):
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

            for method, pick in (
                ("majority", majority),
                ("random", str(rng.choice(MODEL_NAMES))),
            ):
                acc[method]["top1"] += int(pick == best_model)
                acc[method]["top3"] += int(pick == best_model)
                acc[method]["regret"] += best_score - truth[pick]
                acc[method]["n"] += 1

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
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="LODO evaluation of the recommender.")
    parser.add_argument(
        "--output",
        type=str,
        default="reports/recommender_evaluation.csv",
        help="Where to write the results CSV.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    results = evaluate_lodo(top_k=args.top_k)
    print(results.to_string(index=False))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
