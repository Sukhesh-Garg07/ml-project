# Meta-Learning for Automated ML Algorithm Selection
## End-to-End Preprocessing, Meta-Dataset Compilation & Mini-AMLBID Recommender

This repository implements an end-to-end **meta-learning AutoML pipeline** and a **mini-AMLBID** (*Automated ML tool for Big Industrial Data*) pipeline recommender inspired by Garouani et al. (2022), *"Using meta-learning for automated algorithms selection and configuration: an experimental framework for industrial big data"* (*Journal of Big Data* 9, art. 57, doi: `10.1186/s40537-022-00612-4`).

The project consists of two main stages:
1. **Knowledge-Base Construction (`main.py` / `src/pipeline.py`):** Acquires 15 OpenML classification benchmarks, applies distribution-preserving preprocessing, generates 10 stratified non-replacement slices per dataset (150 meta-observations), extracts 23 meta-features ($X_{\text{meta}}$), benchmarks 5 candidate classifiers under Stratified 5-Fold CV on `balanced_accuracy` ($y_{\text{meta}}$), and compiles `data/meta_dataset.csv` ($150 \times 27$) and `data/benchmark_results.csv` ($750$ evaluations).
2. **Pipeline Recommendation, Evaluation & Explainability (`recommend.py` / `src/recommender.py` / `src/evaluate_recommender.py`):** Given a new dataset, extracts its 23 meta-features and recommends a ranked list of candidate pipelines in near-$O(1)$ time without benchmarking every candidate first—with bounded tuning, per-model evaluation metrics, standalone pipeline export, knowledge-base growth, EDA, and meta-feature importance plots.

---

## 1. Pipeline Architecture

```mermaid
flowchart TD
    A["OpenML-CC18 Benchmarks\n(15 Classification Datasets)"] -->|Acquisition & Caching\nsrc/acquisition.py| B["data/raw/&lt;dataset&gt;.csv & _meta.json"]
    B -->|Refined Preprocessing\nsrc/preprocessing.py| C["data/processed/&lt;dataset&gt;_clean.csv"]
    C -->|Stratified Subsampling Without Replacement\nsrc/slicing.py\n5 deterministic + 5 randomized| D["10 Slices per Dataset\n(150 Total Meta-Observations)"]
    D -->|Feature Extraction\nsrc/meta_features.py| E["X_meta: 23 Meta-Features\n(Structural, Statistical, Info, Landmarkers)"]
    D -->|Base-Model Benchmarking\nsrc/benchmark.py\n5-Fold CV on balanced_accuracy| F["y_meta: 5 Candidate Classifiers\n(RF, XGBoost, KNN, LogReg, MLP)"]
    F -->|Performance Logs| G["data/benchmark_results.csv\n(750 Evaluations)"]
    E & F -->|src/build_meta_dataset.py| H["data/meta_dataset.csv\n(150 x 27 Meta-Dataset)"]
    H & G -->|MiniAMLBIDRecommender\nsrc/recommender.py| I["Pipeline Ranking, Tuning, Metrics,\nExport & KB Expansion"]
```

---

## 2. Benchmark Datasets (15 OpenML Datasets)

Defined in `src/acquisition.py` (`BENCHMARK_DATASETS`). Each dataset contributes 10 stratified slices without replacement (150 meta-observations total). Feature counts and class counts reflect `data/processed/*_clean_meta.json` and `data/meta_dataset.csv` after preprocessing:

| Dataset | OpenML ID | Raw Rows | Clean Rows | Features ($D$) | Categorical Ratio | Classes ($C$) | Raw Target Column |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Iris** | 61 | 150 | 147 | 4 | 0.00 | 3 | `class` |
| **German Credit** | 31 | 1,000 | 1,000 | 20 | 0.65 | 2 | `class` |
| **Tic-Tac-Toe** | 50 | 958 | 958 | 9 | 1.00 | 2 | `Class` |
| **Blood Transfusion** | 1464 | 748 | 533 | 4 | 0.00 | 2 | `Class` |
| **Vehicle Silhouettes** | 54 | 846 | 846 | 18 | 0.00 | 4 | `Class` |
| **Breast Cancer (W)** | 15 | 699 | 463 | 9 | 0.00 | 2 | `Class` |
| **Segment** | 40984 | 2,310 | 2,044 | 16 | 0.00 | 7 | `class` |
| **Diabetes (Pima)** | 37 | 768 | 768 | 8 | 0.00 | 2 | `class` |
| **Sonar** | 40 | 208 | 208 | 60 | 0.00 | 2 | `Class` |
| **Spambase** | 44 | 4,601 | 4,210 | 57 | 0.00 | 2 | `class` |
| **Banknote Authentication** | 1462 | 1,372 | 1,348 | 4 | 0.00 | 2 | `Class` |
| **QSAR Biodegradation** | 1494 | 1,055 | 1,052 | 41 | 0.00 | 2 | `Class` |
| **Phoneme** | 1489 | 5,404 | 5,395 | 5 | 0.00 | 2 | `Class` |
| **Churn** | 40701 | 5,000 | 5,000 | 20 | 0.20 | 2 | `class` |
| **Wine** | 187 | 178 | 178 | 13 | 0.00 | 3 | `class` |

---

## 3. Preprocessing & Non-Replacement Slicing

### Refined Preprocessing (`src/preprocessing.py`)
1. **Duplicate & Missing-Target Removal:** Drops identical duplicate rows and any rows with missing target values.
2. **Sanitize Invalid Values:** Replaces `np.inf` and `-np.inf` with `NaN`.
3. **Drop Non-Predictive Features:** Removes constant features (`nunique <= 1`) and identifier-like columns (`id`, `index`, `identity`, `row_id`, `instance_id`, `*_id`, `id_*`, or 100%-unique non-float columns).
4. **Imputation:**
   - Numerical columns: Median imputation (`SimpleImputer(strategy="median")`).
   - Categorical columns: Mode imputation (`SimpleImputer(strategy="most_frequent")`).
5. **Encoding:**
   - Categorical features: `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` to preserve feature dimensionality $D$.
   - Target attribute: `LabelEncoder` mapped to $0, 1, \dots, C-1$ under column `target`.
6. **No Global Scaling or SMOTE:** Raw feature distributions, variances, and class imbalance are preserved for accurate meta-feature measurement.

Clean datasets and metadata are stored under `data/processed/<dataset_name>_clean.csv` and `data/processed/<dataset_name>_clean_meta.json`.

### Stratified Slicing Without Replacement (`src/slicing.py`)
Each cleaned dataset is expanded into **10 stratified slices strictly without replacement** (not bootstraps) using `StratifiedShuffleSplit`, producing **150 unique meta-observations**:
- **5 deterministic slices:** fractions `[0.2, 0.4, 0.6, 0.8, 1.0]` with `random_state=42`.
- **5 randomized slices:** fractions `[0.3, 0.5, 0.7, 0.85, 0.95]` with `random_state=101`.

Sampling without replacement eliminates duplicate rows that would artificially inflate distance-based landmarkers (such as 1-NN accuracy).

---

## 4. Base-Model Candidate Pool & Meta-Target ($y_{\text{meta}}$)

`src/benchmark.py` (`get_candidate_classifiers`) benchmarks 5 diverse classifiers on each slice using **Stratified 5-Fold Cross-Validation** (or `max(2, min(5, min_class_size))` folds on tiny classes) scored on **`balanced_accuracy`**:

1. **RandomForest:** `RandomForestClassifier(random_state=42)`
2. **XGBoost:** `XGBClassifier(eval_metric="logloss", random_state=42)`
3. **KNN:** `Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])`
4. **LogisticRegression:** `Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))])`
5. **MLP:** `Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(max_iter=500, random_state=42))])`

All 750 evaluation rows (`mean`, `std`, `is_best`) are saved in `data/benchmark_results.csv`. Across the 150 slices in `data/meta_dataset.csv`, the empirical `best_model` distribution is:
- `LogisticRegression`: **38**
- `XGBoost`: **38**
- `MLP`: **35**
- `RandomForest`: **31**
- `KNN`: **8**

---

## 5. Meta-Features Reference Matrix ($X_{\text{meta}}$)

`src/meta_features.py` extracts **23 NaN-free meta-features** across 4 categories (stored in `data/meta_dataset.csv` and standalone in `data/meta_features.csv`):
- **General / Structural (6):** `n_instances`, `n_features`, `ratio_n_d`, `n_classes`, `categorical_ratio`, `class_imbalance_ratio`.
- **Statistical (9):** `mean_skewness`, `var_skewness`, `std_skewness`, `mean_kurtosis`, `var_kurtosis`, `std_kurtosis`, `mean_correlation`, `var_correlation`, `mean_abs_correlation`.
- **Information-Theoretic (4):** `class_entropy`, `mean_mutual_info`, `var_mutual_info`, `max_mutual_info`.
- **Landmarkers (4):** `score_1nn` (scaled 1-NN CV accuracy), `score_decision_stump` (`DecisionTreeClassifier(max_depth=1)` CV accuracy), `pymfe_one_nn`, `pymfe_decision_stump` (via `pymfe.mfe.MFE` with safe fallback).

---

## 6. Directory Structure

```text
ml-project/
├── data/
│   ├── demo/
│   │   └── predictive_maintenance.csv          # Synthetic 600-row industrial demo dataset
│   ├── raw/                                    # Cached OpenML CSVs & raw metadata JSONs
│   ├── processed/                              # Clean CSVs & *_clean_meta.json files
│   ├── benchmark_results.csv                   # 750 base-model 5-fold CV logs (150 x 5)
│   ├── meta_features.csv                       # Standalone extracted meta-features (150 x 25)
│   └── meta_dataset.csv                        # Compiled meta-dataset (150 x 27, 0 NaNs)
├── reports/
│   ├── EXECUTIVE_SUMMARY.md                    # Pipeline handoff summary
│   ├── TECHNICAL_METHODOLOGY_REPORT.md         # Detailed methodology report
│   ├── eda_summary.md                          # EDA findings & figure interpretations
│   ├── evaluation_notes.md                     # LODO, per-model metrics, tuning & importance notes
│   ├── recommender_evaluation.csv              # LODO evaluation summary across methods
│   ├── recommender_evaluation_per_dataset.csv  # Per-dataset LODO breakdown
│   ├── preprocessingSlides.md                  # Presentation slide notes
│   └── preprocessingSlides.pptx                # Presentation deck
├── scripts/
│   ├── generate_demo_data.py                   # Generates data/demo/predictive_maintenance.csv
│   ├── eda.py                                  # Generates EDA figures in reports/figures/
│   ├── plot_evaluation.py                      # Generates LODO evaluation figures
│   ├── plot_importance.py                      # Generates meta-feature importance figure
│   ├── show_explainability.py                  # Explainability summary script
│   └── tune_compare.py                         # Default vs grid vs random tuning comparison
├── src/
│   ├── __init__.py
│   ├── acquisition.py                          # OpenML dataset fetching & caching (15 datasets)
│   ├── preprocessing.py                        # Refined preprocessing & sanitization
│   ├── slicing.py                              # Stratified subsampling slicing (no bootstraps)
│   ├── meta_features.py                        # 23 meta-feature extractors (sklearn & pymfe)
│   ├── benchmark.py                            # 5 candidate classifiers 5-fold CV benchmark
│   ├── build_meta_dataset.py                   # Merges X_meta and y_meta into meta_dataset.csv
│   ├── pipeline.py                             # End-to-end orchestration (run_pipeline)
│   ├── recommender.py                          # MiniAMLBIDRecommender, tuning, export, KB growth
│   ├── model_metrics.py                        # Precision/recall/F1 & confusion matrix helper
│   └── evaluate_recommender.py                 # Leave-One-Dataset-Out (LODO) evaluation
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py                        # Preprocessing, slicing, meta-feature & benchmark tests
│   ├── test_recommender.py                     # Recommender, tuning, export & KB tests
│   ├── test_show_explainability.py             # Explainability script tests
│   └── test_v3.py                              # EDA, metrics, tuning-compare & plotting tests
├── main.py                                     # CLI entry point for meta-dataset pipeline
├── recommend.py                                # CLI entry point for mini-AMLBID recommender
├── Train_models.py                             # Standalone LODO RandomForest meta-model script
├── requirements.txt                            # Core Python dependencies
└── README.md
```

---

## 7. Setup & Execution

### Installation
```bash
# Activate virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Install core dependencies
pip install -r requirements.txt
```
> Note: Plotting and evaluation visualization scripts (`Train_models.py`, `src/model_metrics.py`, `scripts/eda.py`, `scripts/plot_evaluation.py`, `scripts/plot_importance.py`) also require `matplotlib`.

### Run End-to-End Pipeline
```bash
python main.py
# Optional flags: --force-download, --raw-dir, --processed-dir, --benchmark-output, --output, --seed
```

### Run Unit Tests
```bash
python -m unittest discover -s tests
```

---

## 8. Recommender (`mini-AMLBID`)

Implemented in `src/recommender.py` (`MiniAMLBIDRecommender`) and `recommend.py`. A small, student-scale implementation of Garouani et al. (2022): extract dataset meta-features, look up a knowledge base of `(meta-features -> best pipeline + performance)`, and recommend a ranked list of pipelines in near-$O(1)$ time *without* benchmarking every candidate on the new data first.

- **Three Recommendation Strategies (`--method`):**
  1. `nearest` *(default)*: Nearest-neighbour lookup in `StandardScaler`-standardized meta-feature space (`n_neighbours=5`), ranking models by recorded `balanced_accuracy` on the closest KB slices. Supports `--distance euclidean|manhattan|cosine`.
  2. `metamodel`: A 200-tree `RandomForestClassifier` trained on `META_FEATURES -> best_model`, returning top-$k$ by predicted class probability.
  3. `paper`: The paper's own meta-model—one `DecisionTreeClassifier(criterion="gini", class_weight={1: 1, 0: 0.7})` per candidate predicting whether it is the top performer (`1`) or not (`0`), ranked by $P(\text{top performer})$.
- **Bounded Hyperparameter Tuning (`--tune`):** Tunes only the rank-1 pick with up to 20 random configs under 3-fold CV (`tune_top_pipeline()`), capped by each model's tuning grid size (e.g., `LogisticRegression` only has 3 `C` values: `{0.1, 1.0, 10.0}`).
- **Knowledge-Base Growth (`--add-to-kb --dataset-name <name>`):** Benchmarks the 5 candidates on the new dataset (5-fold CV), extracts its 23 meta-features, and appends 1 row to `data/meta_dataset.csv` and 5 rows to `data/benchmark_results.csv` (storing only meta-features and scores, never raw data; refuses duplicate dataset names).
- **Fit & Standalone Export (`--fit --export <path.py>`):** Fits the top pipeline on the full dataset and writes a standalone runnable script (`export_pipeline()`, the paper's "Script 2" idea) that rebuilds the pipeline from `src.benchmark` and prints 5-fold CV `balanced_accuracy`.
- **Synthetic Industrial Demo:** `data/demo/predictive_maintenance.csv` (600 rows: `temperature`, `vibration`, `pressure`, `rpm`, `humidity`, `operating_hours` $\rightarrow$ `failure`), generated by `scripts/generate_demo_data.py`.

Deliberately left out compared to the full AMLBID system: 5 candidate classifiers (vs. 8), 15 datasets / 150 slices (vs. 400 datasets), and up to 20-config tuning on the top pick only (vs. 1,000+ configs per classifier).

### Demo
```bash
# Honest LODO-style demo: leave wine out of the knowledge base
python recommend.py --csv data/processed/wine_clean.csv --target target --top-k 3 --exclude-dataset wine

# Paper meta-model and alternative distance metric
python recommend.py --csv data/processed/wine_clean.csv --target target --top-k 3 --exclude-dataset wine --method paper
python recommend.py --csv data/processed/wine_clean.csv --target target --top-k 3 --exclude-dataset wine --distance cosine

# Industrial demo: recommend, fit, and export standalone pipeline
python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --top-k 3 --export recommended_pipeline.py --fit
python recommended_pipeline.py --csv data/demo/predictive_maintenance.csv --target failure

# Tune top pick (up to 20 random configs, 3-fold CV) and grow the KB
python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --top-k 3 --tune
python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --add-to-kb --dataset-name predictive_maintenance
```

### LODO Evaluation (`src/evaluate_recommender.py`, ~12 s on CPU)
```bash
python -m src.evaluate_recommender
```
Results recorded in `reports/recommender_evaluation.csv` (per-dataset breakdown in `reports/recommender_evaluation_per_dataset.csv`):

| Method | Slices | Top-1 Accuracy | Top-3 Hit Rate | Mean Regret | Mean Time (s/slice) | Mean Class-1 Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `metamodel` | 150 | 0.3533 | 0.7533 | 0.0207 | 0.0116 | — |
| `nearest` | 150 | 0.2867 | 0.7400 | 0.0391 | 0.0059 | — |
| `paper` | 150 | 0.2133 | 0.6800 | 0.0290 | 0.0011 | 0.3626 |
| `random` | 150 | 0.1467 | 0.1467 | 0.0504 | 0.0000 | — |
| `majority` | 150 | 0.0067 | 0.0067 | 0.0726 | 0.0000 | — |

> **Honest note on `paper` vs. `metamodel`:** The majority-class baseline is near zero (`0.0067`) because the winning model is dataset-specific. At this scale (15 datasets / 150 slices vs. the paper's 400 datasets and >4M evaluated pipelines), a single binary `DecisionTreeClassifier` per model (`paper`) has limited signal compared to the multi-class `RandomForestClassifier` (`metamodel`).

For a standalone LODO meta-model check with confusion matrix and feature-importance plots (`meta_model_results.csv`, `meta_confusion_matrix.png`, `meta_feature_importance.png`), run `python Train_models.py`.

### v3 — EDA, Per-Model Metrics & Explainability
Added for EDA, evaluation beyond a single accuracy number, and interpretability:

```bash
# EDA: 3 figures + interpretations in reports/eda_summary.md
python scripts/eda.py

# Evaluation figures: top-1/top-3, regret, per-dataset top-1
python scripts/plot_evaluation.py

# Per-model metrics: macro precision/recall/F1 + confusion matrix (src/model_metrics.py)
python recommend.py --csv data/demo/predictive_maintenance.csv --target failure --top-k 3 --metrics

# Tuning comparison: default vs grid vs random for the top pick (also via recommend.py --tune-compare)
python scripts/tune_compare.py --csv data/demo/predictive_maintenance.csv --target failure

# Meta-feature importance (sklearn only, no SHAP/LIME)
python scripts/plot_importance.py
```

All generated figures are saved under `reports/figures/`, with detailed analysis in `reports/eda_summary.md` and `reports/evaluation_notes.md`. On `data/demo/predictive_maintenance.csv`, the top pick (`LogisticRegression`) achieves macro precision `0.7654`, macro recall `0.8241`, macro F1 `0.7817`, and balanced accuracy `0.8241` (5-fold CV predictions), while the tuning comparison ties at `0.8198` 3-fold CV balanced accuracy across default, grid, and random search because `C=1.0` (default) is already optimal among `{0.1, 1.0, 10.0}`.
