# Meta-Learning for Automated ML Algorithm Selection
## End-to-End Preprocessing, Benchmarking & Meta-Dataset Compilation Pipeline

This repository implements the end-to-end preprocessing, data augmentation slicing, base-classifier benchmarking, and meta-dataset compilation pipeline for our automated machine learning (AutoML) algorithm selection project.

The objective of this pipeline is to construct a ready-to-train **meta-dataset** ($M = [X_{\text{meta}} \mid y_{\text{meta}}]$) where:
- Each row represents a distinct dataset observation (stratified subsample slice).
- Features ($X_{\text{meta}}$) represent structural, statistical, information-theoretic, and landmarking meta-features.
- The target label ($y_{\text{meta}}$) represents the empirical winning machine learning algorithm (`best_model`) evaluated under Stratified 5-Fold Cross-Validation on `balanced_accuracy`.

---

## 1. Pipeline Architecture

```mermaid
flowchart TD
    A["OpenML-CC18 Benchmarks\n(15 Datasets)"] -->|Acquisition & Caching| B["data/raw/&lt;dataset&gt;.csv & meta JSON"]
    B -->|Refined Preprocessing\nDrop dupes, Drop constant/IDs,\nSanitize infs, Median/Mode Impute| C["data/processed/&lt;dataset&gt;_clean.csv"]
    C -->|Stratified Subsampling: 0.2, 0.4, 0.6, 0.8, 1.0\n+ 5 Randomised Stratified Subsamples: 0.3, 0.5, 0.7, 0.85, 0.95| D["10 Slices per Dataset\n(150 Total Meta-Observations)"]
    D -->|Feature Extraction\n(sklearn & pymfe)| E["X_meta: 23 Meta-Features\n(Structural, Statistical, Info, Landmarkers)"]
    D -->|Base-Model Benchmarking\n(5-Fold CV on balanced_accuracy)| F["y_meta: Candidate Classifiers\n(RF, XGB, KNN, LogReg, MLP)"]
    F -->|Performance Logs| G["data/benchmark_results.csv"]
    E & F -->|src/build_meta_dataset.py| H["data/meta_dataset.csv\n(Ready-to-Train Meta-Dataset)"]
```

---

## 2. Benchmark Datasets (OpenML-CC18)

We acquire fifteen diverse classification benchmark datasets from OpenML. Each contributes 10 slices (5 stratified subsamples at fractions 0.2, 0.4, 0.6, 0.8, 1.0 + 5 randomised stratified subsamples at fractions 0.3, 0.5, 0.7, 0.85, 0.95, all without replacement — not bootstraps), for 150 meta-observations in total. OpenML IDs are the ones recorded in `reports/TECHNICAL_METHODOLOGY_REPORT.md` and in `data/raw/*_meta.json`; features and classes below are the values in `data/meta_dataset.csv` (after preprocessing).

| Dataset | OpenML ID | Slices | Features ($D$) | Classes ($C$) |
| :--- | :---: | :---: | :---: | :---: |
| **Iris** | 61 | 10 | 4 | 3 |
| **German Credit** | 31 | 10 | 20 | 2 |
| **Tic-Tac-Toe** | 50 | 10 | 9 | 2 |
| **Blood Transfusion** | 1464 | 10 | 4 | 2 |
| **Vehicle Silhouettes** | 54 | 10 | 18 | 4 |
| **Breast Cancer (W)** | 15 | 10 | 9 | 2 |
| **Segment** | 40984 | 10 | 16 | 7 |
| **Diabetes (Pima)** | 37 | 10 | 8 | 2 |
| **Sonar** | 40 | 10 | 60 | 2 |
| **Spambase** | 44 | 10 | 57 | 2 |
| **Banknote Authentication** | 1462 | 10 | 4 | 2 |
| **QSAR Biodegradation** | 1494 | 10 | 41 | 2 |
| **Phoneme** | 1489 | 10 | 5 | 2 |
| **Churn** | 40701 | 10 | 20 | 2 |
| **Wine** | 187 | 10 | 13 | 3 |

---

## 3. Refined Preprocessing Rules

The preprocessing stage enforces strict sanitization while preserving intrinsic dataset topology:
1. **Duplicate Removal:** Identical duplicate rows are detected and removed from all datasets.
2. **Drop Non-Predictive Features:** Removes 100% constant features (zero variance) and identifier columns (`id`, `index`, or 100% unique discrete keys).
3. **Sanitize Invalid Values:** Replaces `np.inf` and `-np.inf` values with `NaN`.
4. **Imputation:**
   - Numerical columns: Median imputation (`SimpleImputer(strategy='median')`).
   - Categorical columns: Most-frequent / mode imputation (`SimpleImputer(strategy='most_frequent')`).
5. **Encoding:**
   - Categorical attributes: Ordinal encoding to preserve original feature dimension $D$.
   - Target attribute: Integer encoded to $0, 1, \dots, C-1$ under column `target`.
6. **No Global Scaling or SMOTE:** Raw feature distributions, variances, and class imbalance are deliberately preserved for accurate meta-feature measurement.

Clean datasets are stored under `data/processed/<dataset_name>_clean.csv`.

---

## 4. Base-Model Candidate Classifiers Pool

We benchmark 5 diverse machine learning paradigms across each dataset slice using **Stratified 5-Fold Cross-Validation** scored on **`balanced_accuracy`**:

1. **Random Forest:** `RandomForestClassifier(random_state=42)`
2. **Gradient Boosted Trees (XGBoost):** `XGBClassifier(eval_metric='logloss', random_state=42)`
3. **K-Nearest Neighbors (Distance-Based):** `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier())])`
4. **Regularized Logistic Regression (Linear):** `Pipeline([('scaler', StandardScaler()), ('logreg', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])`
5. **Multilayer Perceptron (Neural Network Baseline):** `Pipeline([('scaler', StandardScaler()), ('mlp', MLPClassifier(max_iter=500, random_state=42))])`

The highest-scoring algorithm for each slice is designated as `best_model` ($y_{\text{meta}}$). All evaluation metrics and standard deviations are saved in `data/benchmark_results.csv`.

---

## 5. Meta-Features Reference Matrix ($X_{\text{meta}}$)

Each dataset slice is characterized by 23 meta-features across 4 categories:
- **Structural:** `n_instances`, `n_features`, `ratio_n_d`, `n_classes`, `categorical_ratio`, `class_imbalance_ratio`.
- **Statistical:** `mean_skewness`, `var_skewness`, `std_skewness`, `mean_kurtosis`, `var_kurtosis`, `std_kurtosis`, `mean_correlation`, `var_correlation`, `mean_abs_correlation`.
- **Information-Theoretic:** `class_entropy`, `mean_mutual_info`, `var_mutual_info`, `max_mutual_info`.
- **Landmarkers:** `score_1nn`, `score_decision_stump`, `pymfe_one_nn`, `pymfe_decision_stump`.

---

## 6. Directory Structure

```text
ml-project/
├── data/
│   ├── raw/                      # Raw OpenML datasets & metadata JSONs
│   ├── processed/                # Sanitized clean CSVs (imputed, encoded)
│   ├── benchmark_results.csv     # Complete 5-fold CV evaluation logs (750 evaluations)
│   └── meta_dataset.csv          # Final compiled meta-dataset (150 x 26, ready to train)
├── src/
│   ├── __init__.py
│   ├── acquisition.py            # OpenML dataset fetching & caching
│   ├── preprocessing.py          # Refined preprocessing & sanitization
│   ├── slicing.py                # Stratified subsampling slicing (no bootstraps)
│   ├── meta_features.py          # Meta-feature extractors (sklearn & pymfe)
│   ├── benchmark.py              # Candidate base-model 5-fold CV benchmarking
│   ├── build_meta_dataset.py     # Merges X_meta and y_meta into meta_dataset.csv
│   └── pipeline.py               # Orchestration pipeline
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py          # Unit & integration tests
├── main.py                       # CLI execution entry point
├── requirements.txt              # Project dependencies
└── README.md
```

---

## 7. Setup & Execution

### Installation
```bash
# Activate virtual environment
.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### Run End-to-End Pipeline
```bash
python main.py
```

### Run Unit Tests
```bash
python -m unittest discover -s tests
```

## 8. Recommender (mini-AMLBID)

A small implementation of the meta-learning AutoML idea in Garouani et
al. (2022), "Using meta-learning for automated algorithms selection and
configuration: an experimental framework for industrial big data",
*Journal of Big Data* 9, art. 57, 2022, doi:
10.1186/s40537-022-00612-4 — the paper this project mirrors. AMLBID expands to
"Automated ML tool for Big Industrial Data". The full
AMLBID system searches ~1000 configurations over 400 datasets; this is
a 1-day, 3rd-year-level version of the same loop: extract dataset
meta-features, look up a knowledge base of (meta-features → best
pipeline + performance), and recommend a ranked list of pipelines for a
new dataset in near-O(1) time, *without* benchmarking every candidate
on the new data first.

Built (`src/recommender.py`, `recommend.py`):
- Three strategies from the paper: (a) nearest-neighbour in standardised
  meta-feature space, ranking pipelines by recorded balanced_accuracy
  on the most similar slices; (b) a RandomForest meta-model
  (meta-features → best_model) returning top-3 by predicted probability;
  (c) the paper's own meta-model (`--method paper`): one DecisionTree
  per candidate, predicting whether that candidate is the top performer
  (1) or not (0), with `class_weight={1: 1, 0: 0.7}` and `criterion='gini'`,
  ranked by P(top performer). The paper optimises recall of class 1.
- `--distance euclidean|manhattan|cosine` for the nearest-neighbour
  method (default euclidean; cosine is computed on the standardised
  vectors). The paper notes different distance functions can be used
  to match a new dataset against the knowledge base.
- `--tune`: tunes only the top-1 pick with up to 20 random hyperparameter
  configs, 3-fold CV (`tune_top_pipeline()` in `src/recommender.py`) —
  capped by the size of the model's tuning grid, so for LogisticRegression
  only 3 configs are tried (C in {0.1, 1.0, 10.0}).
  The paper searches 1000+ combinations per classifier — that is far
  beyond a student project, so this is an up-to-20-config version of the same
  idea, and it does not always help: on the demo data it picked C=1.0
  (the default, one of the three options tried) with CV 0.8198.
- `--add-to-kb --dataset-name <name>`: after recommending, benchmarks
  the 5 candidates on the new dataset (5-fold CV), extracts its
  meta-features, and appends one row to `data/meta_dataset.csv` and five
  rows to `data/benchmark_results.csv` — meta-features and scores only,
  never the raw data (the paper's confidentiality point: the KB holds
  dataset characteristics, not the data). It refuses if the name is
  already in the KB, so the same dataset cannot be added twice.
- `recommend(df, target, top_k=3)` returns rank, model, expected
  balanced_accuracy from the knowledge base, and a ready-to-fit sklearn
  pipeline (defaults only, via `src/benchmark.get_candidate_classifiers`).
- `fit_recommended()` fits the top pipeline on the new data;
  `export_pipeline()` writes a standalone `recommended_pipeline.py`
  (the paper's "Script 2" idea) that rebuilds the pipeline, fits on a
  CSV path, and prints 5-fold CV balanced_accuracy.
- `src/evaluate_recommender.py` — the file the Technical Methodology
  Report (section 8.4) refers to as `src/evaluate_meta_model.py` —
  leave-one-dataset-out evaluation over the knowledge base, with
  top-1 accuracy, top-3 hit rate, mean regret, and mean recommend
  time, against majority-class and random baselines.
- A synthetic industrial demo dataset, `data/demo/predictive_maintenance.csv`
  (600 rows: temperature / vibration / pressure / rpm / humidity /
  operating_hours → failure), produced by `scripts/generate_demo_data.py`.

Deliberately left out: no 1000-config search (tuning here is up to 20 random
configs for the top pick only, capped by the grid size), no 400 datasets (15 datasets / 150
slices here), and 5 candidate classifiers instead of the paper's 8.

### Demo
```bash
# Honest demo: leave wine out of the knowledge base, like LODO
python recommend.py --csv data/processed/wine_clean.csv --target target --top-k 3 --exclude-dataset wine

# The paper's own meta-model, and a different distance
python recommend.py --csv data/processed/wine_clean.csv --target target --top-k 3 --exclude-dataset wine --method paper
python recommend.py --csv data/processed/wine_clean.csv --target target --top-k 3 --exclude-dataset wine --distance cosine

# Industrial demo: recommend, fit and export the top pipeline
python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --top-k 3 --export recommended_pipeline.py --fit
python recommended_pipeline.py --csv data/demo/predictive_maintenance.csv --target failure

# Tune the top pick (up to 20 random configs, 3-fold CV) and grow the KB
python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --top-k 3 --tune
python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --add-to-kb --dataset-name predictive_maintenance
```

### Evaluation (LODO, 150 slices, ~12 s on CPU)
```bash
python -m src.evaluate_recommender
```
Results on 2026-11-30 (also in `reports/recommender_evaluation.csv`,
per-dataset breakdown in `reports/recommender_evaluation_per_dataset.csv`):
`metamodel` top-1 accuracy 0.353, top-3 hit rate 0.753, mean regret
0.021; `nearest` top-1 0.287, top-3 0.740, mean regret 0.039;
`paper` top-1 0.213, top-3 0.680, mean regret 0.029, mean class-1
recall 0.363; random top-1 0.147, regret 0.050. The majority-class
baseline is near zero (top-1 0.007) — the best model is almost entirely
dataset-specific, which is exactly the problem meta-learning is for.

Honest note on the paper method: it scores worse than the RandomForest
meta-model here. The paper's trees were trained on 400 datasets and
over 4 million evaluated pipelines; this knowledge base has 15 datasets
and 150 slices, so a single DecisionTree per model has little to learn
from — and binary "is it the best?" labels throw away how close the
other models were. That is the expected result at this scale, not a bug.

### v3 — lab-catalogue gaps (EDA, more metrics, explainability)

The UML501 lab catalogue asks every project for EDA, evaluation
beyond one accuracy number, and interpretation, so v3 adds those:

```bash
# EDA: 3 figures + interpretations in reports/eda_summary.md
python scripts/eda.py
# Evaluation figures: top-1/top-3, regret, per-dataset top-1
python scripts/plot_evaluation.py
# Per-model metrics: precision/recall/F1 + confusion matrix
python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --top-k 3 --metrics
# Tuning comparison: default vs grid vs random for the top pick
python scripts/tune_compare.py --csv data/demo/predictive_maintenance.csv --target failure
# Meta-feature importance (sklearn only, no SHAP/LIME)
python scripts/plot_importance.py
```

All figures are in `reports/figures/`; the numbers behind them are
written up in `reports/eda_summary.md` and
`reports/evaluation_notes.md`. On the demo data the top pick
(LogisticRegression) scores precision 0.765, recall 0.824, F1 0.782
(5-fold CV predictions), and the tuning comparison is a tie — all
three approaches give 0.8198 CV balanced_accuracy, because the only
tuned parameter is C and the default (1.0) is already the best of
its three values.
