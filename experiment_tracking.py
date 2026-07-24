import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
)

UNSUPERVISED_EXPERIMENT_NAME = "credit-card-fraud-detection"
SUPERVISED_EXPERIMENT_NAME = "credit-card-fraud-detection-supervised"


def run_already_logged(run_name, experiment_name=UNSUPERVISED_EXPERIMENT_NAME):
    """True if an active MLflow run with this exact name already exists.

    Re-running an experiment script re-executes every earlier block too;
    without this check each re-run silently duplicates every prior run.
    To genuinely redo a run, delete the old one first (or rename this one).
    """
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return False
    matches = client.search_runs(
        [experiment.experiment_id], filter_string=f"tags.mlflow.runName = '{run_name}'"
    )
    return len(matches) > 0


def evaluate_and_log(
    run_name,
    y_train,
    y_train_pred,
    y_train_score,
    y_test,
    y_test_pred,
    y_test_score,
    params,
    threshold,
    notes,
    feature_names,
    figures=None,
    experiment_name=UNSUPERVISED_EXPERIMENT_NAME,
):
    if run_already_logged(run_name, experiment_name):
        print(f"Skipping '{run_name}': already logged in MLflow.")
        return None

    mlflow.set_experiment(experiment_name)

    precision = precision_score(y_test, y_test_pred, pos_label=1)
    recall = recall_score(y_test, y_test_pred, pos_label=1)
    f1 = f1_score(y_test, y_test_pred, pos_label=1)
    accuracy = accuracy_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_score)
    pr_auc = average_precision_score(y_test, y_test_score)

    train_recall = recall_score(y_train, y_train_pred, pos_label=1)
    train_precision = precision_score(y_train, y_train_pred, pos_label=1)
    fraud_recall_gap = train_recall - recall
    fraud_precision_gap = train_precision - precision

    print(f"Threshold (anomaly score cutoff): {threshold:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Fraud recall gap (train - test): {fraud_recall_gap:.4f}")
    print(f"Fraud precision gap (train - test): {fraud_precision_gap:.4f}")

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_param("threshold", threshold)
        mlflow.log_metrics(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": accuracy,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "fraud_recall_gap": fraud_recall_gap,
                "fraud_precision_gap": fraud_precision_gap,
            }
        )
        mlflow.set_tag("notes", notes)
        mlflow.set_tag("features", ", ".join(feature_names))
        if figures:
            for name, fig in figures.items():
                mlflow.log_figure(fig, f"{name}.png")

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fraud_recall_gap": fraud_recall_gap,
        "fraud_precision_gap": fraud_precision_gap,
    }
