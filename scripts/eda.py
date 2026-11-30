"""EDA for the meta-dataset (lab catalogue: at least 3 visualisations
with interpretation).

Reads the real knowledge base -- data/meta_dataset.csv (150 slices)
and data/benchmark_results.csv -- and writes three figures to
reports/figures/. Nothing here is hand-drawn: every number comes
from those two CSVs. Run: python scripts/eda.py

Figures:
  1. best_model_distribution.png -- which model wins most slices.
  2. n_classes_vs_n_instances.png -- dataset size vs number of classes,
     one dot per slice, coloured by winning model.
  3. best_accuracy_by_dataset.png -- best balanced_accuracy per dataset
     (one box per dataset, 10 slices each).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"


def main() -> None:
    meta = pd.read_csv(ROOT / "data" / "meta_dataset.csv")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Which model wins most slices?
    counts = meta["best_model"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(counts.index, counts.values)
    ax.set_title("Best model across the 150 slices (how often each model wins)")
    ax.set_ylabel("Number of slices (out of 150)")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 1, str(v), ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "best_model_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Size vs classes, coloured by winning model.
    fig, ax = plt.subplots(figsize=(7, 5))
    for model, group in meta.groupby("best_model"):
        ax.scatter(
            group["n_instances"], group["n_classes"], label=model, alpha=0.7
        )
    ax.set_xscale("log")
    ax.set_xlabel("Slice size (n_instances, log scale)")
    ax.set_ylabel("Number of classes")
    ax.set_title("Slice size vs number of classes, coloured by winning model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "n_classes_vs_n_instances.png", dpi=150)
    plt.close(fig)

    # 3. Best accuracy per dataset (10 slices each).
    order = meta.groupby("dataset_name")["best_balanced_accuracy"].median().sort_values().index
    data = [meta.loc[meta["dataset_name"] == d, "best_balanced_accuracy"] for d in order]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(data, tick_labels=list(order))
    ax.set_title("Best balanced_accuracy per dataset (10 slices each)")
    ax.set_ylabel("Best balanced_accuracy")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "best_accuracy_by_dataset.png", dpi=150)
    plt.close(fig)

    print(f"Wrote 3 figures to {FIG_DIR}")
    print("Best-model counts:", counts.to_dict())


if __name__ == "__main__":
    main()
