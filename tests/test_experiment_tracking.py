import mlflow
import numpy as np
import pytest

from experiment_tracking import evaluate_and_log, run_already_logged

EXPERIMENT_NAME = "test-experiment-tracking"


@pytest.fixture(autouse=True)
def isolated_mlflow_tracking(tmp_path, monkeypatch):
    # This project's scripts rely on MLflow's local filesystem tracking backend
    # (./mlruns); MLflow 3.x disables it by default in favor of a DB backend.
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(f"file:{tmp_path / 'mlruns'}")
    yield


def _fake_predictions():
    y_train = np.array([0, 0, 0, 1, 1])
    y_train_pred = np.array([0, 0, 0, 1, 0])
    y_train_score = np.array([0.1, 0.2, 0.15, 0.9, 0.4])
    y_test = np.array([0, 0, 1, 1])
    y_test_pred = np.array([0, 0, 1, 0])
    y_test_score = np.array([0.1, 0.2, 0.8, 0.3])
    return y_train, y_train_pred, y_train_score, y_test, y_test_pred, y_test_score


def test_evaluate_and_log_creates_a_run():
    y_train, y_train_pred, y_train_score, y_test, y_test_pred, y_test_score = _fake_predictions()

    result = evaluate_and_log(
        run_name="fake_model_run",
        y_train=y_train,
        y_train_pred=y_train_pred,
        y_train_score=y_train_score,
        y_test=y_test,
        y_test_pred=y_test_pred,
        y_test_score=y_test_score,
        params={"n_estimators": 10},
        threshold=0.5,
        notes="unit test run",
        feature_names=["f1", "f2"],
        experiment_name=EXPERIMENT_NAME,
    )

    assert result is not None
    assert 0.0 <= result["f1"] <= 1.0
    assert run_already_logged("fake_model_run", experiment_name=EXPERIMENT_NAME)


def test_evaluate_and_log_skips_duplicate_run_name():
    y_train, y_train_pred, y_train_score, y_test, y_test_pred, y_test_score = _fake_predictions()

    kwargs = dict(
        run_name="duplicate_guard_run",
        y_train=y_train,
        y_train_pred=y_train_pred,
        y_train_score=y_train_score,
        y_test=y_test,
        y_test_pred=y_test_pred,
        y_test_score=y_test_score,
        params={},
        threshold=0.5,
        notes="first run",
        feature_names=["f1"],
        experiment_name=EXPERIMENT_NAME,
    )

    first = evaluate_and_log(**kwargs)
    second = evaluate_and_log(**kwargs)

    assert first is not None
    assert second is None
