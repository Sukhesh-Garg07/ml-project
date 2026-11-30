"""Evaluation figures for the LODO results (lab catalogue: at least 3
result visualisations, not accuracy alone).

Reads reports/recommender_evaluation.csv (one row per method) and
reports/recommender_evaluation_per_dataset.csv (one row per method
per dataset) and writes three figures to reports/figures/.
Run: python scripts/plot_evaluation.py

Figures:
  1. lodo_top1_top3.png -- top-1 and top-3 by method (grouped bars).
  2. lodo_regret.png -- mean regret by method (lower is better).
  3. lodo_top1_by_dataset.png -- top-1 accuracy by method for each
     of the 15 datasets (grouped bars).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"


def main() -> None:
    summary = pd.read_csv(ROOT / "reports" / "recommender_evaluation.csv")
    per_dataset = pd.read_csv(
        ROOT / "reports" / "recommender_evaluation_per_dataset.csv"
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    methods = list(summary["method"])

    # 1. Top-1 and top-3 by method.
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, summary["top1_accuracy"], width=0.4, label="Top-1 accuracy")
    ax.bar(x + 0.2, summary["top3_hit_rate"], width=0.4, label="Top-3 hit rate")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy / hit rate")
    ax.set_title("LODO results by method (150 slices)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lodo_top1_top3.png", dpi=150)
    plt.close(fig)

    # 2. Mean regret by method (lower is better).
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(methods, summary["mean_regret"])
    ax.set_ylabel("Mean regret (balanced_accuracy lost vs the best model)")
    ax.set_title("Mean regret by method — lower is better (LODO, 150 slices)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lodo_regret.png", dpi=150)
    plt.close(fig)

    # 3. Top-1 by method for each dataset.
    pivot = per_dataset.pivot(
        index="dataset", columns="method", values="top1_accuracy"
    )
    datasets = list(pivot.index)
    x = np.arange(len(datasets))
    width = 0.16
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, method in enumerate(methods):
        ax.bar(x + (i - 2) * width, pivot[method].values, width=width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Top-1 accuracy (10 slices per dataset)")
    ax.set_title("Top-1 accuracy by method and dataset")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lodo_top1_by_dataset.png", dpi=150)
    plt.close(fig)

    print(f"Wrote 3 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
