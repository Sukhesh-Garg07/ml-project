"""Plot meta-feature importance (explainability, sklearn only).

Writes reports/figures/meta_feature_importance.png from the fitted
meta-models: RandomForest meta-model importances and the mean across
the five paper DecisionTrees. Run: python scripts/plot_importance.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.recommender import MiniAMLBIDRecommender, plot_meta_feature_importance


def main() -> None:
    recommender = MiniAMLBIDRecommender().fit()
    rows = recommender.meta_feature_importance(10)
    out = Path("reports") / "figures" / "meta_feature_importance.png"
    plot_meta_feature_importance(rows, out)
    print("Top 10 meta-features by importance:")
    for row in rows:
        print(f"  {row['meta_feature']:<22} RF {row['rf_importance']:.4f}  paper {row['paper_importance']:.4f}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
