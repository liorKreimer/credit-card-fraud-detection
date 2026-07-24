# Credit Card Fraud Detection — Project Log

Reference document for picking this project back up. Covers everything done so far: dataset, files, results, and the methodological lessons learned along the way. Metrics below are pulled directly from MLflow, not from memory.

## Dataset & Setup

- **Source**: Kaggle `mlg-ulb/creditcardfraud`, loaded via `kagglehub.dataset_download(...)`.
- **Shape**: 284,807 transactions, 31 columns (`Time`, `V1`-`V28` PCA-anonymized features, `Amount`, `Class`).
- **Class balance**: 492 fraud / 284,807 total (~0.173%) — extreme imbalance drives most of the methodology below.
- **Split convention used everywhere**: stratified 70/30 train/test, `random_state=42`.

## Project Files

| File | Purpose |
|---|---|
| `main.py` | Initial data load/sanity check |
| `eda.py` | Exploratory analysis: stats, class distribution, correlations, fraud-rate-by-hour, etc. |
| `experiment_tracking.py` | Shared `evaluate_and_log()` / `run_already_logged()` MLflow utilities |
| `anomaly_detection.py` | Unsupervised: Isolation Forest, Local Outlier Factor (LOF) |
| `autoencoder.py` | Unsupervised: Keras autoencoder + architecture sweep |
| `linearity_diagnostics.py` | Diagnostic plots checking Logistic Regression's linearity assumption |
| `supervised_model.py` | Supervised: Logistic Regression, Random Forest, XGBoost |

## EDA Key Findings (`eda.py`)

- Extreme imbalance confirmed (492/284,807).
- Correlation with `Class`: `V17, V14, V12, V10, V16, V3, V7` negatively correlated; `V11, V4, V2` positively correlated. Everything else (including raw `Time`/`Amount`) near-zero linear correlation.
- **The "reduced 10-feature set" used in nearly every model in this project**: `V17, V14, V12, V10, V16, V3, V7, V11, Amount, Hour`.
  - `Hour` is engineered from `Time` (`(Time // 3600) % 24`) and kept despite near-zero *linear* correlation, because fraud rate spikes sharply at hours 2 and 4 — a real but non-monotonic/non-linear signal.
  - `Amount` similarly kept: fraud skews toward smaller amounts, a distributional difference invisible to a correlation coefficient.
- Isolation Forest later confirmed this feature selection empirically: F1 jumped from 0.29 (all 30 features) to 0.55 (reduced 10) — see below.

## Shared Infrastructure (`experiment_tracking.py`)

- **Two separate MLflow experiments**, kept intentionally distinct:
  - `credit-card-fraud-detection` — unsupervised models
  - `credit-card-fraud-detection-supervised` — supervised models
- **Standardized metrics block** via `evaluate_and_log()`: Precision, Recall, F1, Accuracy, ROC-AUC, PR-AUC, Fraud recall gap (train − test), Fraud precision gap (train − test).
- **`run_already_logged()` guard**: re-running an experiment script re-executes every earlier block, silently duplicating already-logged runs. This actually happened — 24 runs were logged before we noticed only 7 were distinct; the duplicates were deleted and this guard added so it can't recur. Every model-fitting function now checks this before training, not just before logging (important for expensive models like LOF/Random Forest/XGBoost).

## Unsupervised Phase Results (`credit-card-fraud-detection`, 11 runs)

| Run | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| `isolation_forest_baseline` (30 feat) | 0.290 | 0.296 | 0.284 | 0.944 | 0.206 |
| `isolation_forest_f1_tuned_threshold` | 0.285 | 0.319 | 0.257 | 0.944 | 0.206 |
| `isolation_forest_reduced_features` (10 feat) | 0.547 | 0.547 | 0.547 | 0.953 | 0.492 |
| `isolation_forest_reduced_n50` | 0.530 | 0.547 | 0.514 | 0.955 | 0.442 |
| `isolation_forest_reduced_n200` | 0.551 | 0.568 | 0.534 | 0.956 | 0.494 |
| `lof_reduced_features` (naive, fraud in train) | 0.000 | 0.000 | 0.000 | 0.493 | 0.002 |
| `lof_reduced_features_legit_only_train` (fixed) | 0.055 | 0.050 | 0.061 | 0.698 | 0.009 |
| `autoencoder_reduced_features` (10-8-4-8-10) | 0.508 | 0.388 | 0.737 | 0.917 | 0.542 |
| `autoencoder_reduced_bottleneck2` (10-8-2-8-10) | 0.437 | 0.344 | 0.601 | 0.931 | 0.501 |
| **`autoencoder_reduced_bottleneck6`** (10-8-6-8-10) | **0.541** | 0.415 | 0.777 | 0.925 | **0.624** |
| `autoencoder_reduced_deeper` (10-8-6-4-6-8-10) | 0.527 | 0.404 | 0.757 | **0.950** | 0.577 |

**Best unsupervised model: `autoencoder_reduced_bottleneck6`** (F1 0.541, PR-AUC 0.624).

## Supervised Phase Results (`credit-card-fraud-detection-supervised`, 19 runs)

| Run | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| `logistic_regression_baseline` (0.5 threshold) | 0.118 | 0.064 | 0.851 | 0.948 | 0.668 |
| `logistic_regression_f1_tuned_threshold` | 0.764 | 0.752 | 0.777 | 0.948 | 0.668 |
| `logistic_regression_robust_scaler` | 0.764 | 0.752 | 0.777 | 0.948 | 0.668 |
| `random_forest_baseline` | 0.843 | 0.942 | 0.764 | 0.930 | 0.815 |
| `random_forest_max_depth_5` | 0.803 | 0.838 | 0.770 | 0.969 | 0.698 |
| `random_forest_max_depth_10` | 0.806 | 0.844 | 0.770 | 0.968 | 0.781 |
| `random_forest_max_depth_20` | 0.842 | 0.949 | 0.757 | 0.931 | 0.816 |
| `random_forest_min_samples_leaf_5` | 0.807 | 0.824 | 0.791 | 0.935 | 0.797 |
| `random_forest_min_samples_leaf_20` | 0.793 | 0.841 | 0.750 | 0.957 | 0.781 |
| `random_forest_min_samples_leaf_50` | 0.800 | 0.803 | 0.797 | 0.966 | 0.750 |
| `xgboost_baseline` | 0.846 | 0.927 | 0.777 | 0.963 | 0.808 |
| `xgboost_max_depth_3` | 0.800 | 0.929 | 0.703 | 0.953 | 0.792 |
| `xgboost_max_depth_9` | 0.829 | 0.898 | 0.770 | 0.963 | 0.811 |
| `xgboost_learning_rate_0.1` (n_est=300) | 0.833 | 0.898 | 0.777 | 0.956 | 0.810 |
| `xgboost_learning_rate_0.05` (n_est=600) | 0.843 | 0.894 | 0.797 | 0.956 | 0.810 |
| `xgboost_min_child_weight_2` | 0.834 | 0.919 | 0.764 | 0.953 | 0.812 |
| **`xgboost_min_child_weight_3`** | **0.848** | 0.914 | 0.791 | 0.951 | 0.813 |
| `xgboost_min_child_weight_5` | 0.831 | 0.911 | 0.764 | 0.960 | 0.818 |
| `xgboost_min_child_weight_10` | 0.829 | 0.879 | 0.784 | 0.961 | 0.814 |

**Best model in the entire project: `xgboost_min_child_weight_3`** (F1 0.848, Precision 0.914, Recall 0.791, ROC-AUC 0.951, PR-AUC 0.813).

## Key Methodological Lessons

These are the reusable insights — worth more than any individual metric:

1. **Feature reduction matters enormously for distance/isolation-based unsupervised models.** Dropping ~20 near-zero-signal features roughly doubled Isolation Forest's F1 and PR-AUC. Irrelevant dimensions dilute the splits/distances these methods rely on.

2. **LOF must be trained on legit-only data.** Training on data that includes the rare fraud rows corrupts LOF's density estimates — if fraud examples cluster near each other in feature space (confirmed via EDA scatter plots), LOF sees that cluster as a locally-normal neighborhood and fails to flag it. Fix: fit the reference structure on `Class == 0` rows only.

3. **Unconstrained tree ensembles can perfectly memorize training data, silently breaking threshold tuning.** Random Forest with default settings (`max_depth=None`, `min_samples_leaf=1`) gave every training fraud row probability exactly 1.0. In-sample threshold tuning collapsed to threshold=1.0 (flags nothing). Out-of-bag predictions were tried next but *also* failed — they average a different, smaller subset of trees than full-ensemble test-time predictions, so a threshold tuned on OOB scores doesn't transfer (collapsed to threshold=0 instead). **The real fix: a genuine held-out validation split** — fit on 80% of train, tune the threshold on the other 20% using the *same final model*. This was applied proactively to XGBoost from the start and worked correctly on the first attempt.

4. **`class_weight='balanced'` distorts probability calibration, not just the decision boundary.** It reweights each fraud training example ~578x more than a legit one (for this fraud rate). This pushes predicted probabilities broadly upward, so the *default* 0.5 threshold gives absurd results (Precision 0.064, Recall 0.851, F1 0.118) — but ROC-AUC/PR-AUC (threshold-independent) are already very good (0.948/0.668). Tuning the threshold via F1-maximization on train (not test) recovered F1 0.764 at a threshold near 0.995. Lesson generalized: **always check whether a bad-looking result is a genuine model problem or a threshold artifact** by looking at ROC-AUC/PR-AUC alongside Precision/Recall/F1.

5. **Feature scaling matters differently depending on model type.** StandardScaler vs. RobustScaler made *no meaningful difference* for Logistic Regression (a linear model absorbs any per-feature affine rescaling into its coefficients) but is *critical* for LOF (distance-based) and the autoencoder (MSE-loss scale-sensitive).

6. **Logistic Regression's real assumption is linearity-in-the-logit, not normality** (a common mix-up with OLS linear regression's residual-normality assumption). Diagnosed properly via component-plus-residual plots (per-feature) and a binned residual plot (overall calibration), both attached as artifacts to the `logistic_regression_f1_tuned_threshold` MLflow run. `Hour` showed the clearest violation — a non-monotonic curve, consistent with its known cyclical fraud-rate pattern that no linear term can represent.

## Current Best Model & Open Threads

- **Overall best: `xgboost_min_child_weight_3`** (F1 0.848) — in the supervised experiment.
- **Best unsupervised: `autoencoder_reduced_bottleneck6`** (F1 0.541, PR-AUC 0.624) — for reference if a non-labeled approach is ever needed again.
- **Discussed but not yet done**:
  - Logistic Regression regularization sweep (`C`, L1 vs L2) — explicitly deferred by request, to revisit later.
  - Further XGBoost tuning (`subsample`, `colsample_bytree`, `gamma`) — not yet explored.
  - Resampling techniques (SMOTE, random oversampling) as an alternative to `class_weight='balanced'`/`scale_pos_weight` — discussed conceptually (see conversation: SMOTE is likely to differ more than random oversampling, which is nearly equivalent to class weighting for convex losses), never implemented.
