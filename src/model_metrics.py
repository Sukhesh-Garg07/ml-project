"""Per-model metrics beyond balanced_accuracy (lab catalogue: do not
rely on accuracy alone).

For a fitted recommended pipeline on one dataset, this reports
macro precision / recall / F1 and a confusion matrix, using
cross_val_predict with 5-fold stratified CV (seed 42). The pipeline
is never scored on the data it was fitted on, so the numbers are an
honest out-of-sample estimate -- the same idea as the 5-fold CV used
for the knowledge base in src/benchmark.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.recommender import prepare_dataframe


def evaluate_model_metrics(
    df: pd.DataFrame,
    target: str,
    pipeline: Any,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Return macro precision/recall/F1, balanced_accuracy and the
    confusion matrix for ``pipeline`` on ``df`` (5-fold CV predictions).

    The dataframe is prepared exactly as the recommender prepares it
    (median/mode imputation, ordinal encoding), so categorical columns
    work the same way they do in recommend.py.
    """
    prepared, _ = prepare_dataframe(df, target)
    X = prepared.drop(columns=[target]).values.astype(float)
    y = prepared[target].values.astype(int)
    labels = sorted(set(y.tolist()))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv)
    cm = confusion_matrix(y, y_pred, labels=labels)
    return {
        "n_rows": int(len(df)),
        "n_classes": int(len(labels)),
        "labels": labels,
        "precision_macro": round(float(precision_score(y, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y, y_pred, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, y_pred)), 4),
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(
    metrics: Dict[str, Any], model_name: str, path: Path | str
) -> Path:
    """Save a plain labelled confusion-matrix figure. Matplotlib only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(metrics["confusion_matrix"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Confusion matrix — {model_name} (5-fold CV predictions)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(cm.shape[1]))
    ax.set_yticks(range(cm.shape[0]))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
