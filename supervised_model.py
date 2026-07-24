import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_curve, precision_recall_curve
from experiment_tracking import evaluate_and_log, run_already_logged, SUPERVISED_EXPERIMENT_NAME

# Load data
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
df = pd.read_csv(f"{path}/creditcard.csv")

# ----- Feature prep (same pattern as anomaly_detection.py / autoencoder.py) -----
df["Hour"] = (df["Time"] // 3600) % 24
df = df.drop(columns=["Time"])

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

reduced_features = ["V17", "V14", "V12", "V10", "V16", "V3", "V7", "V11", "Amount", "Hour"]
X_train_reduced = X_train[reduced_features]
X_test_reduced = X_test[reduced_features]

# StandardScale (fit on train only) - Logistic Regression is scale-sensitive
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_reduced)
X_test_scaled = scaler.transform(X_test_reduced)

# ----- Model: supervised, trained WITH fraud labels (unlike every prior experiment) -----
model = LogisticRegression(class_weight="balanced", random_state=42)
model.fit(X_train_scaled, y_train)

# ----- Scoring: predicted probability of fraud, higher = more anomalous -----
train_scores = model.predict_proba(X_train_scaled)[:, 1]
test_scores = model.predict_proba(X_test_scaled)[:, 1]

# Standard 0.5 probability threshold (class_weight="balanced" already adjusts the
# decision boundary for the imbalance, unlike the contamination-based percentile
# thresholds used for the unsupervised models).
threshold = 0.5
train_pred = pd.Series((train_scores > threshold).astype(int), index=X_train.index)
test_pred = pd.Series((test_scores > threshold).astype(int), index=X_test.index)

# ----- Plots -----
sns.set_theme(style="whitegrid")

fpr, tpr, _ = roc_curve(y_test, test_scores)
roc_fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve (logistic regression)")
roc_fig.tight_layout()

precision, recall, _ = precision_recall_curve(y_test, test_scores)
pr_fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(recall, precision)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve (logistic regression)")
pr_fig.tight_layout()

score_fig, ax = plt.subplots(figsize=(8, 4))
sns.kdeplot(x=test_scores, hue=y_test.values, common_norm=False, ax=ax)
ax.set_xlabel("Predicted probability of fraud")
ax.set_title("Predicted Probability Distribution by True Class (logistic regression)")
score_fig.tight_layout()

evaluate_and_log(
    run_name="logistic_regression_baseline",
    y_train=y_train,
    y_train_pred=train_pred,
    y_train_score=train_scores,
    y_test=y_test,
    y_test_pred=test_pred,
    y_test_score=test_scores,
    params=model.get_params(),
    threshold=threshold,
    notes=(
        "Supervised baseline: first model trained WITH fraud labels (all prior "
        "experiments were unsupervised/trained on legit-only or unlabeled data). "
        "Same reduced 10-feature set as our best unsupervised models "
        "(V17,V14,V12,V10,V16,V3,V7,V11,Amount,Hour), StandardScaled (fit on train "
        "only). LogisticRegression with class_weight='balanced' to handle the "
        "0.17% fraud rate, standard 0.5 probability threshold (the balanced class "
        "weighting already adjusts the decision boundary, unlike the "
        "contamination-based percentile thresholds used for Isolation "
        "Forest/LOF/autoencoder)."
    ),
    feature_names=reduced_features,
    figures={"roc_curve": roc_fig, "pr_curve": pr_fig, "score_distribution": score_fig},
    experiment_name=SUPERVISED_EXPERIMENT_NAME,
)

# ----- Threshold tuning: maximize F1, chosen on the TRAIN set only -----
# (tuning on train, not test, avoids leaking test-set information into the
# threshold choice; same model/scores as logistic_regression_baseline, only the
# threshold changes - same approach used for isolation_forest_f1_tuned_threshold)
train_precision, train_recall, pr_thresholds = precision_recall_curve(y_train, train_scores)
train_f1 = 2 * train_precision * train_recall / (train_precision + train_recall + 1e-12)
best_idx = train_f1[:-1].argmax()  # last PR point has no corresponding threshold
tuned_threshold = pr_thresholds[best_idx]

tuned_train_pred = pd.Series((train_scores > tuned_threshold).astype(int), index=X_train.index)
tuned_test_pred = pd.Series((test_scores > tuned_threshold).astype(int), index=X_test.index)

f1_fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(pr_thresholds, train_f1[:-1])
ax.axvline(
    tuned_threshold, color="red", linestyle="--",
    label=f"Chosen threshold = {tuned_threshold:.4f} (train F1 = {train_f1[best_idx]:.4f})",
)
ax.set_xlabel("Threshold")
ax.set_ylabel("F1 (train set)")
ax.set_title("F1 vs Threshold, logistic regression (train set)")
ax.legend()
f1_fig.tight_layout()

evaluate_and_log(
    run_name="logistic_regression_f1_tuned_threshold",
    y_train=y_train,
    y_train_pred=tuned_train_pred,
    y_train_score=train_scores,
    y_test=y_test,
    y_test_pred=tuned_test_pred,
    y_test_score=test_scores,
    params=model.get_params(),
    threshold=tuned_threshold,
    notes=(
        "Same LogisticRegression fit/scores as logistic_regression_baseline; only "
        "the classification threshold changed. Instead of the standard 0.5 "
        "probability cutoff, threshold is chosen by maximizing F1 on the train "
        "set's precision-recall curve, then applied unchanged to the test set."
    ),
    feature_names=reduced_features,
    figures={
        "roc_curve": roc_fig,
        "pr_curve": pr_fig,
        "score_distribution": score_fig,
        "f1_vs_threshold": f1_fig,
    },
    experiment_name=SUPERVISED_EXPERIMENT_NAME,
)

# ----- RobustScaler instead of StandardScaler -----
# EDA showed Amount has heavy outliers; RobustScaler (median/IQR-based) is less
# sensitive to them than StandardScaler (mean/std-based). Same model, same
# reduced features, same F1-tuned threshold method - only the scaler changes.
robust_scaler = RobustScaler()
X_train_robust = robust_scaler.fit_transform(X_train_reduced)
X_test_robust = robust_scaler.transform(X_test_reduced)

robust_model = LogisticRegression(class_weight="balanced", random_state=42)
robust_model.fit(X_train_robust, y_train)

robust_train_scores = robust_model.predict_proba(X_train_robust)[:, 1]
robust_test_scores = robust_model.predict_proba(X_test_robust)[:, 1]

robust_train_precision, robust_train_recall, robust_pr_thresholds = precision_recall_curve(
    y_train, robust_train_scores
)
robust_train_f1 = (
    2 * robust_train_precision * robust_train_recall
    / (robust_train_precision + robust_train_recall + 1e-12)
)
robust_best_idx = robust_train_f1[:-1].argmax()
robust_tuned_threshold = robust_pr_thresholds[robust_best_idx]

robust_train_pred = pd.Series(
    (robust_train_scores > robust_tuned_threshold).astype(int), index=X_train.index
)
robust_test_pred = pd.Series(
    (robust_test_scores > robust_tuned_threshold).astype(int), index=X_test.index
)

robust_fpr, robust_tpr, _ = roc_curve(y_test, robust_test_scores)
robust_roc_fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(robust_fpr, robust_tpr)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve (logistic regression, RobustScaler)")
robust_roc_fig.tight_layout()

robust_precision, robust_recall, _ = precision_recall_curve(y_test, robust_test_scores)
robust_pr_fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(robust_recall, robust_precision)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve (logistic regression, RobustScaler)")
robust_pr_fig.tight_layout()

robust_score_fig, ax = plt.subplots(figsize=(8, 4))
sns.kdeplot(x=robust_test_scores, hue=y_test.values, common_norm=False, ax=ax)
ax.set_xlabel("Predicted probability of fraud")
ax.set_title("Predicted Probability Distribution by True Class (RobustScaler)")
robust_score_fig.tight_layout()

robust_f1_fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(robust_pr_thresholds, robust_train_f1[:-1])
ax.axvline(
    robust_tuned_threshold, color="red", linestyle="--",
    label=f"Chosen threshold = {robust_tuned_threshold:.4f} "
    f"(train F1 = {robust_train_f1[robust_best_idx]:.4f})",
)
ax.set_xlabel("Threshold")
ax.set_ylabel("F1 (train set)")
ax.set_title("F1 vs Threshold, logistic regression RobustScaler (train set)")
ax.legend()
robust_f1_fig.tight_layout()

evaluate_and_log(
    run_name="logistic_regression_robust_scaler",
    y_train=y_train,
    y_train_pred=robust_train_pred,
    y_train_score=robust_train_scores,
    y_test=y_test,
    y_test_pred=robust_test_pred,
    y_test_score=robust_test_scores,
    params=robust_model.get_params(),
    threshold=robust_tuned_threshold,
    notes=(
        "Same as logistic_regression_f1_tuned_threshold (reduced feature set, "
        "LogisticRegression with class_weight='balanced', F1-tuned threshold "
        "chosen on the train set), except features are scaled with RobustScaler "
        "(median/IQR-based) instead of StandardScaler (mean/std-based). EDA "
        "showed Amount has heavy outliers, which RobustScaler is designed to be "
        "less sensitive to."
    ),
    feature_names=reduced_features,
    figures={
        "roc_curve": robust_roc_fig,
        "pr_curve": robust_pr_fig,
        "score_distribution": robust_score_fig,
        "f1_vs_threshold": robust_f1_fig,
    },
    experiment_name=SUPERVISED_EXPERIMENT_NAME,
)

# ----- Random Forest: no linearity/distributional assumptions -----
# Diagnostics (linearity_diagnostics.py) showed the logit-linearity assumption
# is violated for several features (most clearly Hour, which EDA already showed
# has a non-monotonic, cyclical relationship with fraud rate - a spike at hours
# 2 and 4 that no linear term can represent). Random Forest makes no such
# assumption. Same reduced features, UNSCALED (tree-based models are
# scale-invariant), same class_weight='balanced' + F1-tuned threshold
# methodology (tuned on a held-out validation split - see below) for a fair
# comparison.
#
# Threshold tuning needs a held-out VALIDATION split, not in-sample predict_proba
# on the same rows the model was fit on. An unconstrained 100-tree forest
# perfectly memorizes the training set (verified: fraction of train scores ==
# 1.0 exactly equals the train fraud rate - every single training fraud row got
# probability 1.0), so in-sample scores collapse to a degenerate {0,1}
# distribution and any threshold tuned on them is meaningless.
#
# Out-of-bag (OOB) predictions were tried first as a fix, but they average over
# a DIFFERENT, smaller subset of trees (~37 of 100, whichever didn't see a given
# row) than the full-ensemble predict_proba used on the test set - a threshold
# tuned on that different-granularity OOB distribution didn't transfer (still
# collapsed, to threshold=0 this time). The correct fix: fit on a further
# train/validation split, tune the threshold on the validation set using the
# SAME final fitted model's predict_proba (matching granularity with test).
X_train_fit, X_val, y_train_fit, y_val = train_test_split(
    X_train_reduced, y_train, test_size=0.2, stratify=y_train, random_state=42
)


def run_tree_model(model, run_name, notes):
    if run_already_logged(run_name, SUPERVISED_EXPERIMENT_NAME):
        print(f"Skipping '{run_name}': already logged in MLflow.")
        return None

    model.fit(X_train_fit, y_train_fit)

    val_scores = model.predict_proba(X_val)[:, 1]
    test_scores = model.predict_proba(X_test_reduced)[:, 1]

    val_precision, val_recall, pr_thresholds = precision_recall_curve(y_val, val_scores)
    val_f1 = 2 * val_precision * val_recall / (val_precision + val_recall + 1e-12)
    best_idx = val_f1[:-1].argmax()
    tuned_threshold = pr_thresholds[best_idx]

    val_pred = pd.Series((val_scores > tuned_threshold).astype(int), index=y_val.index)
    test_pred = pd.Series((test_scores > tuned_threshold).astype(int), index=X_test.index)

    fpr_, tpr_, _ = roc_curve(y_test, test_scores)
    roc_fig_, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr_, tpr_)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve ({run_name})")
    roc_fig_.tight_layout()

    precision_, recall_, _ = precision_recall_curve(y_test, test_scores)
    pr_fig_, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall_, precision_)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve ({run_name})")
    pr_fig_.tight_layout()

    score_fig_, ax = plt.subplots(figsize=(8, 4))
    sns.kdeplot(x=test_scores, hue=y_test.values, common_norm=False, ax=ax)
    ax.set_xlabel("Predicted probability of fraud")
    ax.set_title(f"Predicted Probability Distribution by True Class ({run_name})")
    score_fig_.tight_layout()

    f1_fig_, ax = plt.subplots(figsize=(8, 4))
    ax.plot(pr_thresholds, val_f1[:-1])
    ax.axvline(
        tuned_threshold, color="red", linestyle="--",
        label=f"Chosen threshold = {tuned_threshold:.4f} (val F1 = {val_f1[best_idx]:.4f})",
    )
    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1 (validation set)")
    ax.set_title(f"F1 vs Threshold ({run_name}, validation set)")
    ax.legend()
    f1_fig_.tight_layout()

    return evaluate_and_log(
        run_name=run_name,
        y_train=y_val,
        y_train_pred=val_pred,
        y_train_score=val_scores,
        y_test=y_test,
        y_test_pred=test_pred,
        y_test_score=test_scores,
        params=model.get_params(),
        threshold=tuned_threshold,
        notes=notes,
        feature_names=reduced_features,
        figures={
            "roc_curve": roc_fig_,
            "pr_curve": pr_fig_,
            "score_distribution": score_fig_,
            "f1_vs_threshold": f1_fig_,
        },
        experiment_name=SUPERVISED_EXPERIMENT_NAME,
    )


rf_baseline_notes = (
    "No linearity/distributional assumptions, unlike Logistic Regression "
    "(linearity_diagnostics.py showed the logit-linearity assumption is "
    "violated, most clearly for Hour). Same reduced 10-feature set, "
    "UNSCALED (tree-based, scale-invariant). RandomForestClassifier "
    "(n_estimators=100, class_weight='balanced'), fit on 80% of the training "
    "data with the remaining 20% held out as a validation set for threshold "
    "tuning (F1-maximized on validation predict_proba). An unconstrained "
    "forest perfectly memorizes its own training rows (in-sample scores "
    "collapse to {0,1}), and even out-of-bag predictions didn't transfer "
    "cleanly (different tree-subset granularity than full-ensemble test "
    "scores) - a genuine held-out validation split, scored by the same "
    "final model used on test, was the fix. 'Train' metrics below are this "
    "validation set's performance, not the actual training rows."
)
run_tree_model(
    RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
    "random_forest_baseline",
    rf_baseline_notes,
)

# ----- Regularization sweep: constrain tree complexity to fix the memorization -----
# problem directly (rather than working around it with the validation split),
# and see whether it also improves generalization / test performance.
for depth in (5, 10, 20):
    run_tree_model(
        RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42, max_depth=depth
        ),
        f"random_forest_max_depth_{depth}",
        rf_baseline_notes + f" Only change from random_forest_baseline: max_depth={depth} "
        "(was unlimited) - directly caps how deep any tree can grow.",
    )

for leaf in (5, 20, 50):
    run_tree_model(
        RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42, min_samples_leaf=leaf
        ),
        f"random_forest_min_samples_leaf_{leaf}",
        rf_baseline_notes + f" Only change from random_forest_baseline: "
        f"min_samples_leaf={leaf} (was 1) - requires each leaf to contain at "
        "least this many samples, preventing single-row memorization.",
    )

# ----- XGBoost: gradient-boosted trees -----
# Same held-out validation split methodology as Random Forest, applied
# proactively from the start rather than rediscovering the same
# in-sample-memorization/degenerate-threshold failure mode.
scale_pos_weight = (y_train_fit == 0).sum() / (y_train_fit == 1).sum()
run_tree_model(
    XGBClassifier(n_estimators=100, scale_pos_weight=scale_pos_weight, random_state=42),
    "xgboost_baseline",
    (
        "Gradient-boosted trees, another non-linear/non-parametric model. Same "
        "reduced 10-feature set, UNSCALED (tree-based, scale-invariant). "
        "scale_pos_weight (ratio of legit to fraud in the training-fit split) is "
        "XGBoost's equivalent of sklearn's class_weight='balanced'. Threshold "
        "F1-tuned on the same held-out validation split used for Random Forest, "
        "applied proactively here given what we learned there (unconstrained "
        "tree ensembles can perfectly memorize training rows, making in-sample "
        "threshold tuning meaningless)."
    ),
)

# ----- Hyperparameter sweep: the 3 most critical knobs for this task structure -----
# (severe imbalance, tabular, small absolute minority count, real risk of trees
# over-specializing to individual rare-class rows - as directly observed with
# Random Forest).
xgb_notes_prefix = "Only change from xgboost_baseline: "

# 1. max_depth - tree complexity. RF showed depth constraints materially change
# results here (shallower trees -> notably higher ROC-AUC).
for depth in (3, 9):
    run_tree_model(
        XGBClassifier(
            n_estimators=100, scale_pos_weight=scale_pos_weight,
            random_state=42, max_depth=depth,
        ),
        f"xgboost_max_depth_{depth}",
        xgb_notes_prefix + f"max_depth={depth} (was 6, XGBoost's default).",
    )

# 2. learning_rate, paired with n_estimators (lower rate needs more rounds to
# reach comparable boosting capacity) - the single most consequential lever for
# gradient boosting's bias-variance trade-off.
for lr, n_est in ((0.1, 300), (0.05, 600)):
    run_tree_model(
        XGBClassifier(
            n_estimators=n_est, scale_pos_weight=scale_pos_weight,
            random_state=42, learning_rate=lr,
        ),
        f"xgboost_learning_rate_{lr}",
        xgb_notes_prefix + f"learning_rate={lr} (was 0.3) with n_estimators={n_est} "
        "(was 100) to keep total boosting capacity comparable.",
    )

# 3. min_child_weight - XGBoost's analog to Random Forest's min_samples_leaf,
# which meaningfully affected RF results. Especially relevant since
# scale_pos_weight inflates fraud rows' effective weight, so without a floor,
# trees can carve out tiny leaves isolating individual (weighted) fraud rows.
for mcw in (2, 3, 5, 10):
    run_tree_model(
        XGBClassifier(
            n_estimators=100, scale_pos_weight=scale_pos_weight,
            random_state=42, min_child_weight=mcw,
        ),
        f"xgboost_min_child_weight_{mcw}",
        xgb_notes_prefix + f"min_child_weight={mcw} (was 1).",
    )

plt.show()
