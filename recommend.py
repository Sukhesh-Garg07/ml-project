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

from src.recommender import MiniAMLBIDRecommender, export_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend a ranked list of pipelines for a new dataset."
    )
    parser.add_argument("--csv", required=True, help="CSV file with a target column.")
    parser.add_argument("--target", default="target", help="Target column name.")
    parser.add_argument("--top-k", type=int, default=3, help="How many pipelines to rank.")
    parser.add_argument(
        "--method",
        choices=["nearest", "metamodel"],
        default="nearest",
        help="Recommendation strategy (default: nearest-neighbour).",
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
        df, target=args.target, top_k=args.top_k, method=args.method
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

    if args.export:
        if not args.fit:
            print("\nNote: --export without --fit exports the top pipeline unfitted.")
        top = ranking[0]
        pipeline, _ = recommender.fit_recommended(
            df, target=args.target, rank=1, method=args.method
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
