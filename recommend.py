"""CLI for the mini-AMLBID recommender.

Example (honest demo: leave the demo dataset out of the knowledge base):
    python recommend.py --csv data/processed/wine_clean.csv --target target --top-k 3 --exclude-dataset wine

    python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --top-k 3 --export recommended_pipeline.py --fit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.recommender import (
    MiniAMLBIDRecommender,
    add_to_knowledge_base,
    export_pipeline,
    tune_top_pipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend a ranked list of pipelines for a new dataset."
    )
    parser.add_argument("--csv", required=True, help="CSV file with a target column.")
    parser.add_argument("--target", default="target", help="Target column name.")
    parser.add_argument("--top-k", type=int, default=3, help="How many pipelines to rank.")
    parser.add_argument(
        "--method",
        choices=["nearest", "metamodel", "paper"],
        default="nearest",
        help="Recommendation strategy: nearest-neighbour (default), "
        "metamodel (RandomForest), or paper (the paper's DecisionTree "
        "meta-model).",
    )
    parser.add_argument(
        "--distance",
        choices=["euclidean", "manhattan", "cosine"],
        default="euclidean",
        help="Distance for the nearest-neighbour method (default: euclidean).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Tune the top recommended pipeline with 20 random configs "
        "(3-fold CV) instead of using its defaults.",
    )
    parser.add_argument(
        "--add-to-kb",
        action="store_true",
        help="After recommending, benchmark this dataset and add it to the "
        "knowledge base (needs --dataset-name). Refuses if the name is "
        "already in the knowledge base.",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Name for this dataset when using --add-to-kb.",
    )
    parser.add_argument(
        "--exclude-dataset",
        default=None,
        help="Dataset name to leave out of the knowledge base (honest demo / LODO).",
    )
    parser.add_argument(
        "--export",
        default=None,
        help="Write the top recommended pipeline to this standalone .py file.",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Fit the top recommended pipeline on the full data (needed with --export).",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    recommender = MiniAMLBIDRecommender(exclude_dataset=args.exclude_dataset).fit()

    start = time.perf_counter()
    ranking = recommender.recommend(
        df,
        target=args.target,
        top_k=args.top_k,
        method=args.method,
        distance=args.distance,
    )
    elapsed = time.perf_counter() - start

    print(f"\nDataset: {args.csv}  ({len(df)} rows, target={args.target!r})")
    print(f"Method: {args.method}  |  Knowledge base: {len(recommender.meta)} slices")
    print(f"Recommendation time: {elapsed:.2f} s (no candidate was benchmarked)\n")
    print(f"{'rank':<5}{'model':<20}{'expected bal. acc.':<20}{'source':<18}")
    for entry in ranking:
        print(
            f"{entry['rank']:<5}{entry['model']:<20}"
            f"{entry['expected_balanced_accuracy']:<20}{entry['source']:<18}"
        )

    if args.tune:
        _, tuned, cv_score = tune_top_pipeline(
            df,
            target=args.target,
            rank=1,
            method=args.method,
            exclude_dataset=args.exclude_dataset,
            distance=args.distance,
        )
        print(f"\nTuned top pick ({tuned['model']}): 3-fold CV balanced_accuracy {cv_score:.4f}")
        print(f"Tuned params: {tuned['tuned_params']}")

    if args.add_to_kb:
        if not args.dataset_name:
            parser.error("--add-to-kb needs --dataset-name")
        try:
            meta_row, winner = add_to_knowledge_base(
                df, target=args.target, dataset_name=args.dataset_name
            )
        except ValueError as exc:
            print(f"\nNot added to the knowledge base: {exc}")
        else:
            print(
                f"\nAdded {args.dataset_name!r} to the knowledge base "
                f"(best model on it: {winner['best_model']}, "
                f"balanced_accuracy {winner['best_balanced_accuracy']:.4f}). "
                "Only its meta-features and scores were stored, not the raw data."
            )

    if args.export:
        if not args.fit:
            print("\nNote: --export without --fit exports the top pipeline unfitted.")
        top = ranking[0]
        pipeline, _ = recommender.fit_recommended(
            df, target=args.target, rank=1, method=args.method, distance=args.distance
        )
        path = export_pipeline(
            pipeline,
            Path(args.export),
            model_name=top["model"],
            expected_balanced_accuracy=top["expected_balanced_accuracy"],
        )
        print(f"\nExported top pipeline ({top['model']}) to {path}")
        print(f"Run it with: python {path} --csv {args.csv} --target {args.target}")


if __name__ == "__main__":
    main()
