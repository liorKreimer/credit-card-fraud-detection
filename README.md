# Credit Card Fraud Detection

![CI](https://github.com/liorKreimer/credit-card-fraud-detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3-green)
![MLflow](https://img.shields.io/badge/MLflow-3.14-blue)

A from-scratch comparison of unsupervised and supervised approaches to detecting
fraudulent credit card transactions in a highly imbalanced dataset (492 fraud cases
out of 284,807 transactions, ~0.17%). Every experiment run — 30 in total — is tracked
with MLflow: metrics, parameters, and diagnostic plots are logged for each run, not
just the best one.

**Best result: XGBoost — F1 0.848, Precision 0.914, Recall 0.791, ROC-AUC 0.951, PR-AUC 0.813.**

## Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Methodology & Key Lessons](#methodology--key-lessons)
- [Further Reading](#further-reading)

## Overview

This project explores fraud detection on the Kaggle
[`mlg-ulb/creditcardfraud`](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
dataset (284,807 transactions; PCA-anonymized features `V1`-`V28`, plus `Time` and
`Amount`) from two angles:

- **Unsupervised** — Isolation Forest, Local Outlier Factor, and a Keras autoencoder,
  treating fraud as an anomaly-detection problem without using labels during training.
- **Supervised** — Logistic Regression, Random Forest, and XGBoost, using labels
  directly, with careful decision-threshold tuning for the ~0.17% positive class.

A shared `experiment_tracking.py` module standardizes evaluation (Precision, Recall,
F1, Accuracy, ROC-AUC, PR-AUC, plus train/test generalization gaps) and MLflow logging
across every model, so results are directly comparable.

Exploratory analysis (`eda.py`) directly shaped the modeling approach — most notably
the reduced 10-feature set used throughout (`V17, V14, V12, V10, V16, V3, V7, V11,
Amount, Hour`) and the engineered `Hour` feature, which shows a clear non-linear fraud-rate
signal despite near-zero linear correlation:

<p align="center">
  <img src="assets/plots/eda_correlation_with_class.png" width="48%" alt="Correlation of each feature with Class">
  <img src="assets/plots/eda_fraud_rate_by_hour.png" width="48%" alt="Fraud rate by hour of day, spiking sharply at hours 2 and 4">
</p>

## Results

### Supervised (best overall)

| Model | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **XGBoost** (tuned `min_child_weight`) | **0.848** | 0.914 | 0.791 | 0.951 | 0.813 |
| Random Forest (baseline) | 0.843 | 0.942 | 0.764 | 0.930 | 0.815 |
| Logistic Regression (tuned threshold) | 0.764 | 0.752 | 0.777 | 0.948 | 0.668 |

<p align="center">
  <img src="assets/plots/xgboost_score_distribution.png" width="48%" alt="XGBoost predicted score distribution, fraud vs. legitimate">
  <img src="assets/plots/xgboost_pr_curve.png" width="48%" alt="XGBoost precision-recall curve">
</p>

### Unsupervised (best)

| Model | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Autoencoder (10-8-6-8-10, bottleneck=6) | 0.541 | 0.415 | 0.777 | 0.925 | 0.624 |
| Isolation Forest (10-feature, n=200) | 0.551 | 0.568 | 0.534 | 0.956 | 0.494 |
| Local Outlier Factor (legit-only training) | 0.055 | 0.050 | 0.061 | 0.698 | 0.009 |

<p align="center">
  <img src="assets/plots/autoencoder_score_distribution.png" width="60%" alt="Autoencoder reconstruction error distribution, fraud vs. legitimate">
</p>

All 30 runs (11 unsupervised + 19 supervised) with full metrics are in
[`PROJECT_LOG.md`](PROJECT_LOG.md).

## Project Structure

```
.
├── main.py                     # Initial data load / sanity check
├── eda.py                      # Exploratory analysis (distributions, correlations, fraud-by-hour)
├── experiment_tracking.py      # Shared MLflow evaluate_and_log() / run_already_logged() utilities
├── anomaly_detection.py        # Unsupervised: Isolation Forest, LOF
├── autoencoder.py              # Unsupervised: Keras autoencoder + architecture sweep
├── linearity_diagnostics.py    # Diagnostics for Logistic Regression's linearity assumption
├── supervised_model.py         # Supervised: Logistic Regression, Random Forest, XGBoost
├── requirements.txt
├── requirements-dev.txt        # Dev-only deps (pytest)
├── assets/plots/               # Result plots referenced in this README (from MLflow artifacts)
├── tests/
│   └── test_experiment_tracking.py  # Unit tests for the MLflow duplicate-run guard
├── .github/workflows/ci.yml    # CI: dependency install, compile check, pytest
└── PROJECT_LOG.md              # Full experiment log: every run, every lesson learned
```

## Setup

Requires Python 3.12+ and a free [Kaggle](https://www.kaggle.com/) account — the
dataset is downloaded at runtime via `kagglehub` and is not stored in this repo.

```bash
git clone https://github.com/liorKreimer/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`kagglehub` will prompt for Kaggle authentication on first run (browser login, or a
`kaggle.json` API token — see the [kagglehub docs](https://github.com/Kaggle/kagglehub)).

## Usage

Run scripts directly from the project root (imports resolve relative to it):

```bash
python eda.py                    # exploratory analysis + plots
python anomaly_detection.py      # Isolation Forest / LOF, logged to MLflow
python autoencoder.py            # Keras autoencoder architecture sweep, logged to MLflow
python supervised_model.py       # Logistic Regression / Random Forest / XGBoost, logged to MLflow
python linearity_diagnostics.py  # Logistic Regression assumption diagnostics

mlflow ui                        # view all runs at http://127.0.0.1:5000
```

Each script guards against duplicate MLflow runs via `run_already_logged()`, so
re-running a script is safe. MLflow's local tracking store (`mlruns/`) is created
automatically on first run and is gitignored.

### Running Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

Tests exercise `experiment_tracking.py`'s logging/duplicate-guard logic against a
temporary local MLflow store — no network access or Kaggle credentials required, so
they also run in CI on every push.

## Methodology & Key Lessons

The most reusable takeaways from this project (full detail and reasoning in
[`PROJECT_LOG.md`](PROJECT_LOG.md)):

1. **Feature reduction matters enormously for distance/isolation-based methods.**
   Dropping ~20 near-zero-signal features roughly doubled Isolation Forest's F1 and
   PR-AUC.
2. **LOF must be trained on legit-only data** — fraud rows cluster together in
   feature space, so including them corrupts LOF's local-density reference and
   silences its detections entirely.
3. **Unconstrained tree ensembles can perfectly memorize the training set**,
   silently breaking in-sample threshold tuning (and out-of-bag scores don't fix
   it either, for subtle reasons). Fix: tune the decision threshold on a genuine
   held-out validation split.
4. **`class_weight='balanced'` distorts probability calibration**, not just the
   decision boundary — a bad-looking Precision/Recall/F1 at the default 0.5
   threshold should always be checked against threshold-independent metrics
   (ROC-AUC, PR-AUC) before concluding the model itself is bad.
5. **Feature scaling matters differently by model type**: irrelevant for Logistic
   Regression (a linear model absorbs affine rescaling into its coefficients), but
   critical for LOF and the autoencoder (both distance/loss-scale sensitive).
6. **Logistic Regression's real assumption is linearity-in-the-logit**, not
   residual normality (a common mix-up with OLS) — diagnosed via
   component-plus-residual plots, which caught a genuine violation in the
   engineered `Hour` feature:

   <p align="center">
     <img src="assets/plots/logistic_regression_partial_residuals.png" width="80%" alt="Partial residual plots per feature, showing a non-linear pattern for the Hour feature">
   </p>

## Further Reading

[`PROJECT_LOG.md`](PROJECT_LOG.md) is the full working log kept during development:
dataset statistics, all 30 MLflow runs with complete metrics, and expanded discussion
behind each lesson above.
