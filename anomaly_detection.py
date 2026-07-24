import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import roc_curve, precision_recall_curve
from experiment_tracking import evaluate_and_log, run_already_logged

# Load data
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
df = pd.read_csv(f"{path}/creditcard.csv")

# ----- Feature prep -----
df["Hour"] = (df["Time"] // 3600) % 24
df = df.drop(columns=["Time"])

X = df.drop(columns=["Class"])
y = df["Class"]

# ----- Train/test split -----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Scale Amount (fit on train only, to avoid leaking test info)
scaler = RobustScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train["Amount"] = scaler.fit_transform(X_train[["Amount"]])
X_test["Amount"] = scaler.transform(X_test[["Amount"]])

# ----- Model -----
train_fraud_rate = y_train.mean()
model = IsolationForest(
    n_estimators=100, contamination=train_fraud_rate, random_state=42
)
model.fit(X_train)  # unsupervised: no labels used here

# ----- Scoring -----
train_scores = -model.score_samples(X_train)  # higher = more anomalous
anomaly_scores = -model.score_samples(X_test)

# Explicit threshold (equivalent to what model.predict() applies internally via
# model.offset_, but exposed here so it can be printed/logged and, later, replaced
# with a different threshold-selection rule).
threshold = -model.offset_
train_pred = pd.Series((train_scores > threshold).astype(int), index=X_train.index)
y_pred = pd.Series((anomaly_scores > threshold).astype(int), index=X_test.index)

# ----- Plots (built first so they can be attached to the MLflow run) -----
sns.set_theme(style="whitegrid")

# ROC curve
fpr, tpr, _ = roc_curve(y_test, anomaly_scores)
roc_fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
roc_fig.tight_layout()

# Precision-Recall curve
precision, recall, _ = precision_recall_curve(y_test, anomaly_scores)
pr_fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(recall, precision)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve")
pr_fig.tight_layout()

# Anomaly score distribution by true class
score_fig, ax = plt.subplots(figsize=(8, 4))
sns.kdeplot(x=anomaly_scores, hue=y_test.values, common_norm=False, ax=ax)
ax.set_xlabel("Anomaly score")
ax.set_title("Anomaly Score Distribution by True Class")
score_fig.tight_layout()

# ----- Evaluation + tracking -----
evaluate_and_log(
    run_name="isolation_forest_baseline",
    y_train=y_train,
    y_train_pred=train_pred,
    y_train_score=train_scores,
    y_test=y_test,
    y_test_pred=y_pred,
    y_test_score=anomaly_scores,
    params=model.get_params(),
    threshold=threshold,
    notes=(
        "Hour engineered from Time (raw Time dropped); Amount RobustScaled "
        "(fit on train only); all V1-V28 kept as-is; IsolationForest fit "
        "unsupervised on train features only, contamination set to train fraud rate."
    ),
    feature_names=list(X.columns),
    figures={"roc_curve": roc_fig, "pr_curve": pr_fig, "score_distribution": score_fig},
)

# ----- Threshold tuning: maximize F1, chosen on the TRAIN set only -----
# (tuning on train, not test, avoids leaking test-set information into the
# threshold choice; the underlying model/scores are unchanged from above)
train_precision, train_recall, pr_thresholds = precision_recall_curve(y_train, train_scores)
train_f1 = 2 * train_precision * train_recall / (train_precision + train_recall + 1e-12)
best_idx = train_f1[:-1].argmax()  # last PR point has no corresponding threshold
tuned_threshold = pr_thresholds[best_idx]

tuned_train_pred = pd.Series((train_scores > tuned_threshold).astype(int), index=X_train.index)
tuned_y_pred = pd.Series((anomaly_scores > tuned_threshold).astype(int), index=X_test.index)

# F1-vs-threshold curve, marking the chosen point
f1_fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(pr_thresholds, train_f1[:-1])
ax.axvline(
    tuned_threshold, color="red", linestyle="--",
    label=f"Chosen threshold = {tuned_threshold:.4f} (train F1 = {train_f1[best_idx]:.4f})",
)
ax.set_xlabel("Threshold")
ax.set_ylabel("F1 (train set)")
ax.set_title("F1 vs Threshold (train set)")
ax.legend()
f1_fig.tight_layout()

evaluate_and_log(
    run_name="isolation_forest_f1_tuned_threshold",
    y_train=y_train,
    y_train_pred=tuned_train_pred,
    y_train_score=train_scores,
    y_test=y_test,
    y_test_pred=tuned_y_pred,
    y_test_score=anomaly_scores,
    params=model.get_params(),
    threshold=tuned_threshold,
    notes=(
        "Same IsolationForest fit/scores as isolation_forest_baseline; only the "
        "classification threshold changed. Instead of the contamination-derived "
        "cutoff, threshold is chosen by maximizing F1 on the train set's "
        "precision-recall curve, then applied unchanged to the test set."
    ),
    feature_names=list(X.columns),
    figures={
        "roc_curve": roc_fig,
        "pr_curve": pr_fig,
        "score_distribution": score_fig,
        "f1_vs_threshold": f1_fig,
    },
)

# ----- Reduced-feature runs: only the EDA top-correlated V features + Amount/Hour -----
reduced_features = ["V17", "V14", "V12", "V10", "V16", "V3", "V7", "V11", "Amount", "Hour"]
X_train_reduced = X_train[reduced_features]
X_test_reduced = X_test[reduced_features]


def run_anomaly_model(model_, X_tr, X_te, y_tr, y_te, feature_names, run_name, notes, X_fit=None):
    if run_already_logged(run_name):
        print(f"Skipping '{run_name}': already logged in MLflow.")
        return None

    model_.fit(X_tr if X_fit is None else X_fit)

    train_scores_ = -model_.score_samples(X_tr)
    test_scores_ = -model_.score_samples(X_te)
    threshold_ = -model_.offset_

    train_pred_ = pd.Series((train_scores_ > threshold_).astype(int), index=X_tr.index)
    test_pred_ = pd.Series((test_scores_ > threshold_).astype(int), index=X_te.index)

    fpr_, tpr_, _ = roc_curve(y_te, test_scores_)
    roc_fig_, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr_, tpr_)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve ({run_name})")
    roc_fig_.tight_layout()

    precision_, recall_, _ = precision_recall_curve(y_te, test_scores_)
    pr_fig_, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall_, precision_)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve ({run_name})")
    pr_fig_.tight_layout()

    score_fig_, ax = plt.subplots(figsize=(8, 4))
    sns.kdeplot(x=test_scores_, hue=y_te.values, common_norm=False, ax=ax)
    ax.set_xlabel("Anomaly score")
    ax.set_title(f"Anomaly Score Distribution by True Class ({run_name})")
    score_fig_.tight_layout()

    return evaluate_and_log(
        run_name=run_name,
        y_train=y_tr,
        y_train_pred=train_pred_,
        y_train_score=train_scores_,
        y_test=y_te,
        y_test_pred=test_pred_,
        y_test_score=test_scores_,
        params=model_.get_params(),
        threshold=threshold_,
        notes=notes,
        feature_names=feature_names,
        figures={"roc_curve": roc_fig_, "pr_curve": pr_fig_, "score_distribution": score_fig_},
    )


reduced_notes = (
    "Same hyperparameters as isolation_forest_baseline; feature set reduced to "
    "the 8 EDA top-correlated V features (V17, V14, V12, V10, V16, V3, V7, V11) "
    "plus Amount and Hour (kept despite low linear correlation with Class - EDA "
    "showed non-linear signal for both: fraud skews to smaller Amounts, and "
    "fraud rate spikes at hours 2 and 4). Contamination-based threshold, not "
    "F1-tuned."
)
run_anomaly_model(
    IsolationForest(n_estimators=100, contamination=train_fraud_rate, random_state=42),
    X_train_reduced, X_test_reduced, y_train, y_test,
    reduced_features, "isolation_forest_reduced_features", reduced_notes,
)

# ----- n_estimators sweep on the reduced-feature model -----
for n in (50, 200):
    run_anomaly_model(
        IsolationForest(n_estimators=n, contamination=train_fraud_rate, random_state=42),
        X_train_reduced, X_test_reduced, y_train, y_test,
        reduced_features,
        f"isolation_forest_reduced_n{n}",
        reduced_notes + f" Only change from isolation_forest_reduced_features: n_estimators={n} (was 100).",
    )

# ----- Local Outlier Factor: a different (density-based) algorithm on the same -----
# ----- reduced feature set. LOF is distance-based, unlike IsolationForest, so   -----
# ----- features are additionally StandardScaled (fit on train only).           -----
lof_scaler = StandardScaler()
X_train_lof = pd.DataFrame(
    lof_scaler.fit_transform(X_train_reduced), columns=reduced_features, index=X_train_reduced.index
)
X_test_lof = pd.DataFrame(
    lof_scaler.transform(X_test_reduced), columns=reduced_features, index=X_test_reduced.index
)

run_anomaly_model(
    LocalOutlierFactor(n_neighbors=20, contamination=train_fraud_rate, novelty=True, n_jobs=-1),
    X_train_lof, X_test_lof, y_train, y_test,
    reduced_features, "lof_reduced_features",
    (
        "Same reduced feature set as isolation_forest_reduced_features, but "
        "density-based Local Outlier Factor (n_neighbors=20, sklearn default) "
        "instead of isolation-based IsolationForest. Features additionally "
        "StandardScaled (fit on train only) since LOF is distance-based, unlike "
        "IsolationForest which is scale-invariant. Contamination-based threshold. "
        "NAIVE SETUP: fit on the full training set, including its ~0.17% fraud rows "
        "mixed in with legit ones. Result: near-random (ROC-AUC ~0.49) - see "
        "lof_reduced_features_legit_only_train for why and the fix."
    ),
)

# LOF is density-based: when fit on data that includes the rare fraud rows, and
# those frauds happen to cluster near each other in feature space (as seen in the
# V17-vs-V14 scatter from EDA), LOF sees that cluster as a locally-dense "normal"
# neighborhood and fails to flag similar fraud in the test set. Fitting the
# reference structure on legit-only rows (the standard setup for density-based
# novelty detection) avoids this. Only the .fit() data changes; scoring/threshold
# below still uses the full train set (with fraud) so the train/test gap metrics
# stay meaningful.
run_anomaly_model(
    LocalOutlierFactor(n_neighbors=20, contamination=train_fraud_rate, novelty=True, n_jobs=-1),
    X_train_lof, X_test_lof, y_train, y_test,
    reduced_features, "lof_reduced_features_legit_only_train",
    (
        "Same as lof_reduced_features (reduced feature set, StandardScaled, "
        "contamination-based threshold), except the model is fit only on legit "
        "(Class=0) training rows instead of the full training set. This is the "
        "standard setup for density-based novelty detection, and fixes the "
        "near-random result of the naive lof_reduced_features run: LOF trained on "
        "data that includes clustered fraud examples treats that cluster as a "
        "normal dense neighborhood and misses similar fraud at test time."
    ),
    X_fit=X_train_lof[y_train == 0],
)

plt.show()
