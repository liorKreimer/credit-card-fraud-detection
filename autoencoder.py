import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, precision_recall_curve
from tensorflow import keras
from tensorflow.keras import layers
from experiment_tracking import evaluate_and_log, run_already_logged

# Load data
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
df = pd.read_csv(f"{path}/creditcard.csv")

# ----- Feature prep (same pattern as anomaly_detection.py) -----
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

train_fraud_rate = y_train.mean()

# StandardScale (fit on train only) - MSE reconstruction loss needs comparable feature scales
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_reduced)
X_test_scaled = scaler.transform(X_test_reduced)

# Train only on legit rows - same lesson as the LOF experiment: the model should
# learn what "normal" looks like, not be confused by the rare fraud rows mixed in.
X_train_legit = X_train_scaled[(y_train == 0).values]

n_features = X_train_legit.shape[1]


def build_autoencoder(hidden_layers, n_features):
    model = keras.Sequential([keras.Input(shape=(n_features,))])
    for size in hidden_layers:
        model.add(layers.Dense(size, activation="relu"))
    for size in reversed(hidden_layers[:-1]):
        model.add(layers.Dense(size, activation="relu"))
    model.add(layers.Dense(n_features, activation="linear"))
    model.compile(optimizer="adam", loss="mse")
    return model


def run_autoencoder(hidden_layers, run_name, notes):
    if run_already_logged(run_name):
        print(f"Skipping '{run_name}': already logged in MLflow.")
        return None

    autoencoder = build_autoencoder(hidden_layers, n_features)

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    history = autoencoder.fit(
        X_train_legit, X_train_legit,
        validation_split=0.1,
        epochs=100,
        batch_size=256,
        callbacks=[early_stopping],
        verbose=2,
    )
    epochs_run = len(history.history["loss"])

    # Scoring: reconstruction error (MSE per row), higher = more anomalous
    train_reconstruction = autoencoder.predict(X_train_scaled, verbose=0)
    test_reconstruction = autoencoder.predict(X_test_scaled, verbose=0)
    train_scores = np.mean((X_train_scaled - train_reconstruction) ** 2, axis=1)
    test_scores = np.mean((X_test_scaled - test_reconstruction) ** 2, axis=1)

    # Threshold: percentile of LEGIT-ONLY train reconstruction error, analogous to the
    # contamination-based offset_ used for IsolationForest/LOF elsewhere.
    legit_train_reconstruction = autoencoder.predict(X_train_legit, verbose=0)
    legit_train_scores = np.mean((X_train_legit - legit_train_reconstruction) ** 2, axis=1)
    threshold = np.percentile(legit_train_scores, 100 * (1 - train_fraud_rate))

    train_pred = pd.Series((train_scores > threshold).astype(int), index=X_train.index)
    test_pred = pd.Series((test_scores > threshold).astype(int), index=X_test.index)

    sns.set_theme(style="whitegrid")

    fpr, tpr, _ = roc_curve(y_test, test_scores)
    roc_fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve ({run_name})")
    roc_fig.tight_layout()

    precision, recall, _ = precision_recall_curve(y_test, test_scores)
    pr_fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve ({run_name})")
    pr_fig.tight_layout()

    score_fig, ax = plt.subplots(figsize=(8, 4))
    sns.kdeplot(x=test_scores, hue=y_test.values, common_norm=False, ax=ax)
    ax.set_xlabel("Reconstruction error")
    ax.set_title(f"Reconstruction Error Distribution by True Class ({run_name})")
    score_fig.tight_layout()

    architecture = "-".join(
        [str(n_features)] + [str(s) for s in hidden_layers]
        + [str(s) for s in reversed(hidden_layers[:-1])] + [str(n_features)]
    )

    return evaluate_and_log(
        run_name=run_name,
        y_train=y_train,
        y_train_pred=train_pred,
        y_train_score=train_scores,
        y_test=y_test,
        y_test_pred=test_pred,
        y_test_score=test_scores,
        params={
            "architecture": architecture,
            "epochs_run": epochs_run,
            "batch_size": 256,
            "optimizer": "adam",
            "loss": "mse",
        },
        threshold=threshold,
        notes=notes,
        feature_names=reduced_features,
        figures={"roc_curve": roc_fig, "pr_curve": pr_fig, "score_distribution": score_fig},
    )


baseline_notes = (
    "Same reduced 10-feature set as isolation_forest_reduced_features / "
    "lof_reduced_features_legit_only_train, StandardScaled (fit on train only). "
    "Feedforward autoencoder (10-8-4-8-10, ReLU hidden, linear output, MSE loss, "
    "Adam), trained only on legit (Class=0) training rows (same reasoning as the "
    "LOF fix). Anomaly score = per-row reconstruction MSE. Threshold set to the "
    "(1 - train fraud rate) percentile of legit-only train reconstruction error, "
    "analogous to the contamination-based threshold used for IsolationForest/LOF."
)
run_autoencoder([8, 4], "autoencoder_reduced_features", baseline_notes)

run_autoencoder(
    [8, 2], "autoencoder_reduced_bottleneck2",
    baseline_notes + " Only change from autoencoder_reduced_features: tighter "
    "bottleneck (2 instead of 4), i.e. architecture 10-8-2-8-10.",
)

run_autoencoder(
    [8, 6], "autoencoder_reduced_bottleneck6",
    baseline_notes + " Only change from autoencoder_reduced_features: wider "
    "bottleneck (6 instead of 4), i.e. architecture 10-8-6-8-10.",
)

run_autoencoder(
    [8, 6, 4], "autoencoder_reduced_deeper",
    baseline_notes + " Only change from autoencoder_reduced_features: one extra "
    "layer on each side, same bottleneck size (4), i.e. architecture "
    "10-8-6-4-6-8-10.",
)

plt.show()
