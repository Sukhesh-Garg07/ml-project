"""Tuning comparison for the top pick (lab Project 11 style).

Compares default vs grid search vs random search (up to 20 configs) for the
top recommended pipeline on one dataset, all on the same 3-fold CV,
and prints CV balanced_accuracy, configs tried, and wall time for
each. Run, for example:
    python scripts/tune_compare.py --csv data/demo/predictive_maintenance.csv --target failure
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.recommender import compare_tuning


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare tuning approaches for the top pick.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--target", default="target")
    parser.add_argument("--method", choices=["nearest", "metamodel", "paper"], default="nearest")
    parser.add_argument("--exclude-dataset", default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    rows = compare_tuning(
        df, target=args.target, method=args.method, exclude_dataset=args.exclude_dataset
    )
    print(f"\n{'approach':<10}{'model':<20}{'configs':<10}{'CV bal. acc.':<14}{'time (s)':<10}best params")
    for r in rows:
        print(
            f"{r['approach']:<10}{r['model']:<20}{r['configs_tried']:<10}"
            f"{r['cv_balanced_accuracy']:<14}{r['time_s']:<10}{r['best_params']}"
        )


if __name__ == "__main__":
    main()
