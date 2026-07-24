import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from experiment_tracking import SUPERVISED_EXPERIMENT_NAME

TARGET_RUN_NAME = "logistic_regression_f1_tuned_threshold"

# ----- Reproduce the exact setup of logistic_regression_f1_tuned_threshold -----
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
df = pd.read_csv(f"{path}/creditcard.csv")

df["Hour"] = (df["Time"] // 3600) % 24
df = df.drop(columns=["Time"])

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

reduced_features = ["V17", "V14", "V12", "V10", "V16", "V3", "V7", "V11", "Amount", "Hour"]
X_train_reduced = X_train[reduced_features]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_reduced)

model = LogisticRegression(class_weight="balanced", random_state=42)
model.fit(X_train_scaled, y_train)

p = model.predict_proba(X_train_scaled)[:, 1]
y_train_arr = y_train.values

# Pearson residuals: (observed - predicted) / sqrt(predicted * (1 - predicted))
eps = 1e-9
pearson_resid = (y_train_arr - p) / np.sqrt(np.clip(p * (1 - p), eps, None))

# ----- Diagnostic 1: component-plus-residual (partial residual) plots -----
# For feature j: partial_residual = pearson_residual + coef_j * x_scaled_j
# Overlay the straight reference line (perfect linearity) vs. a binned-average
# trend (the actual empirical relationship). Curvature = non-linearity in the logit.
n_bins = 15
fig, axes = plt.subplots(2, 5, figsize=(22, 9))
curvature_summary = []

for idx, feature in enumerate(reduced_features):
    ax = axes.flatten()[idx]
    coef = model.coef_[0][idx]
    x = X_train_scaled[:, idx]
    partial_resid = pearson_resid + coef * x

    # Binned MEDIAN trend (robust to the extreme Pearson-residual blowups that
    # occur for a handful of points whose predicted probability is near 0 or 1 -
    # a mean-based bin would let one such point dominate the whole plot's scale)
    bin_edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    bin_edges[-1] += 1e-9
    bin_idx = np.digitize(x, bin_edges[1:-1])
    bin_x = np.array([np.median(x[bin_idx == b]) for b in range(n_bins)])
    bin_y = np.array([np.median(partial_resid[bin_idx == b]) for b in range(n_bins)])

    # Non-linearity score: mean absolute deviation of the binned trend from the
    # straight reference line, relative to the reference line's own scale.
    reference_at_bins = coef * bin_x
    deviation = np.abs(bin_y - reference_at_bins)
    curvature_score = deviation.mean() / (np.abs(reference_at_bins).mean() + eps)
    curvature_summary.append((feature, curvature_score))

    sample_idx = np.random.RandomState(42).choice(len(x), size=min(5000, len(x)), replace=False)
    ax.scatter(x[sample_idx], partial_resid[sample_idx], s=3, alpha=0.15, color="gray")
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, coef * x_line, color="blue", linestyle="--", label="Linear (assumed)")
    ax.plot(bin_x, bin_y, color="red", linewidth=2, label="Empirical (binned median)")
    ax.set_title(f"{feature} (curvature={curvature_score:.2f})")
    ax.set_xlabel(f"{feature} (scaled)")
    ax.set_ylabel("Partial residual")
    # Robust y-limits: a handful of near-0/near-1 predicted-probability points
    # produce huge Pearson-residual outliers that would otherwise swamp the axis.
    y_lo, y_hi = np.percentile(partial_resid, [1, 99])
    pad = 0.1 * (y_hi - y_lo)
    ax.set_ylim(y_lo - pad, y_hi + pad)
    if idx == 0:
        ax.legend(fontsize=8)

fig.suptitle("Component-Plus-Residual Plots: Linearity-in-the-Logit Check per Feature")
fig.tight_layout()

print("=== Non-linearity score per feature (higher = more curvature) ===")
for feature, score in sorted(curvature_summary, key=lambda t: -t[1]):
    print(f"  {feature}: {score:.3f}")

# ----- Diagnostic 2: binned residual plot (Gelman & Hill) -----
order = np.argsort(p)
p_sorted = p[order]
resid_sorted = (y_train_arr - p)[order]  # raw residual, standard for this plot

n_gh_bins = 40
bin_size = len(p_sorted) // n_gh_bins
bin_means_p, bin_means_resid, bin_se = [], [], []
for i in range(n_gh_bins):
    start, end = i * bin_size, (i + 1) * bin_size if i < n_gh_bins - 1 else len(p_sorted)
    chunk_p = p_sorted[start:end]
    chunk_r = resid_sorted[start:end]
    bin_means_p.append(chunk_p.mean())
    bin_means_resid.append(chunk_r.mean())
    bin_se.append(chunk_r.std() / np.sqrt(len(chunk_r)))

bin_means_p = np.array(bin_means_p)
bin_means_resid = np.array(bin_means_resid)
bin_se = np.array(bin_se)

binned_fig, ax = plt.subplots(figsize=(9, 5))
ax.axhline(0, color="black", linewidth=1)
ax.fill_between(
    bin_means_p, -2 * bin_se, 2 * bin_se, color="gray", alpha=0.3, label="±2 SE band"
)
ax.plot(bin_means_p, bin_means_resid, "o-", color="red", markersize=4)
ax.set_xlabel("Mean predicted probability (per bin)")
ax.set_ylabel("Mean residual (observed - predicted)")
ax.set_title("Binned Residual Plot (Gelman & Hill) - Overall Calibration Check")
ax.legend()
binned_fig.tight_layout()

# ----- Attach both figures to the EXISTING logistic_regression_f1_tuned_threshold run -----
client = MlflowClient()
experiment = client.get_experiment_by_name(SUPERVISED_EXPERIMENT_NAME)
matches = client.search_runs(
    [experiment.experiment_id], filter_string=f"tags.mlflow.runName = '{TARGET_RUN_NAME}'"
)
if not matches:
    raise RuntimeError(f"Could not find run '{TARGET_RUN_NAME}' to attach diagnostics to.")
target_run_id = matches[0].info.run_id

with mlflow.start_run(run_id=target_run_id):
    mlflow.log_figure(fig, "partial_residual_plots.png")
    mlflow.log_figure(binned_fig, "binned_residual_plot.png")

print(f"\nAttached diagnostic plots to existing run '{TARGET_RUN_NAME}' ({target_run_id[:8]}).")

plt.show()
