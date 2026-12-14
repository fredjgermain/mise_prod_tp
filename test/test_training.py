'''training.py: main() end to end on synthetic data, MLflow run content, registry promotion (temporary store).'''
import json

import joblib
import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

import training
from common.tracking import MODEL_NAME, alias_version
from domain.feature_engineering import LAG_COLS, calendar_columns

SMALL_PARAMS = {"max_depth": 3, "learning_rate": 0.3, "n_estimators": 30}
SPLIT = "2026-02-15"                                   # fixed_db: 2026-01-01 .. 2026-03-01


@pytest.fixture(autouse=True)
def small_model(monkeypatch):
    monkeypatch.setattr(training, "DEFAULT_PARAMS", SMALL_PARAMS)


def train(db, tmp_path, *extra) -> int:
    return training.main(["--split", SPLIT, "--db", str(db), "--model-out", str(tmp_path / "model.joblib"),
                          "--metrics-out", str(tmp_path / "metrics.json"), *extra])


def last_run() -> pd.Series:
    return mlflow.search_runs(experiment_names=["taxi-training"], order_by=["start_time DESC"]).iloc[0]


def test_main_logs_run_and_registers_champion(fixed_db, tmp_path, mlflow_store):
    db, _ = fixed_db
    assert train(db, tmp_path) == 0
    run = last_run()
    assert run["tags.stage"] == "training" and run["tags.registry"].startswith("v1 @champion")
    assert run["params.split"].startswith(SPLIT) and run["params.n_estimators"] == "30"
    assert run["metrics.r2"] >= training.MIN_R2 and run["metrics.train_duration_s"] > 0
    assert str(alias_version("champion")) == "1"

    artifacts = {a.path for a in MlflowClient().list_artifacts(run["run_id"])}
    assert {"metrics.json", "features.json", "feature_importance.json", "learning_curve.json", "figures"} <= artifacts
    figures = {a.path for a in MlflowClient().list_artifacts(run["run_id"], "figures")}
    assert figures == {"figures/test_last_2_weeks.png", "figures/learning_curve.png"}
    features = mlflow.artifacts.load_dict(f"runs:/{run['run_id']}/features.json")["features"]
    signature = mlflow.models.get_model_info(f"models:/{MODEL_NAME}@champion").signature.inputs.input_names()
    assert signature == features and features[:len(LAG_COLS)] == LAG_COLS


def test_overfitting_metrics_logged(fixed_db, tmp_path, mlflow_store):
    db, _ = fixed_db
    train(db, tmp_path)
    run = last_run()
    assert run["metrics.train_r2"] >= run["metrics.r2"]                    # the model fits its own data at least as well
    assert run["metrics.r2_gap"] == pytest.approx(run["metrics.train_r2"] - run["metrics.r2"])
    assert run["metrics.mae_ratio"] == pytest.approx(run["metrics.mae"] / run["metrics.train_mae"])
    assert 1 <= run["metrics.best_n_trees"] <= SMALL_PARAMS["n_estimators"]
    assert run["metrics.best_test_rmse"] <= run["metrics.final_test_rmse"]
    curve = mlflow.artifacts.load_dict(f"runs:/{run['run_id']}/learning_curve.json")
    assert curve["metric"] == "rmse" and len(curve["train"]) == len(curve["test"]) == SMALL_PARAMS["n_estimators"]
    assert curve["test"][-1] == pytest.approx(run["metrics.rmse"], rel=1e-3)   # last point = the logged test RMSE


def test_overfit_metrics_values():
    train_m = {"r2": 0.98, "mae": 2.0, "rmse": 3.0, "mae_pct": 0.05}
    test_m = {"r2": 0.90, "mae": 5.0, "rmse": 7.0, "mae_pct": 0.12}
    out = training.overfit_metrics(train_m, test_m, {"train": [9, 5, 3, 2], "test": [9, 6, 5, 5.5]})
    assert out["r2_gap"] == pytest.approx(0.08) and out["mae_ratio"] == pytest.approx(2.5)
    assert out["best_n_trees"] == 3 and out["best_test_rmse"] == 5 and out["final_test_rmse"] == 5.5
    assert out["train_r2"] == 0.98 and out["train_mae_pct"] == 0.05


def test_early_stopping_chooses_trees_on_validation(fixed_db, tmp_path, mlflow_store):
    '''Early stopping on the last 7 days of the training set; the model is refit with that number of trees.'''
    db, _ = fixed_db
    assert train(db, tmp_path, "--val-days", "7", "--max-trees", "200", "--patience", "10") == 0
    run = last_run()
    assert run["params.early_stopping"] == "on" and run["params.max_trees"] == "200"
    n = int(run["params.n_estimators"])
    assert 1 <= n <= 200 and run["metrics.val_r2"] > 0
    assert pd.Timestamp(run["params.val_start"]) == pd.Timestamp(SPLIT) - pd.Timedelta(days=7)   # ends before the test set
    assert joblib.load(tmp_path / "model.joblib")["model"].get_params()["n_estimators"] == n
    curve = mlflow.artifacts.load_dict(f"runs:/{run['run_id']}/learning_curve.json")
    assert len(curve["train"]) == n


def test_early_stopping_skipped_when_training_set_too_short(fixed_db, tmp_path, mlflow_store):
    db, _ = fixed_db                                                     # 45 days of training: 60 can't be held out
    train(db, tmp_path)
    run = last_run()
    assert run["params.early_stopping"].startswith("skipped") and "params.val_start" not in run
    assert run["params.n_estimators"] == str(SMALL_PARAMS["n_estimators"])


def test_no_early_stopping(fixed_db, tmp_path, mlflow_store):
    db, _ = fixed_db
    train(db, tmp_path, "--no-early-stopping", "--val-days", "7")
    assert last_run()["params.early_stopping"] == "off" and last_run()["params.n_estimators"] == "30"


def test_early_stopping_on_by_default():
    # (DEFAULT_PARAMS itself is replaced by SMALL_PARAMS in this file: see small_model)
    assert training.TrainCliDto().early_stopping and training.TrainCliDto().val_days == 60


def test_main_writes_local_copies(fixed_db, tmp_path, mlflow_store):
    db, _ = fixed_db
    train(db, tmp_path)
    saved = joblib.load(tmp_path / "model.joblib")
    assert saved["params"] == SMALL_PARAMS and saved["mlflow_run_id"] == last_run()["run_id"]
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["split_time"].startswith(SPLIT) and metrics["n"] > 0


def test_param_override(fixed_db, tmp_path, mlflow_store):
    db, _ = fixed_db
    train(db, tmp_path, "--param.max-depth", "2", "--param.n-estimators", "5")
    saved = joblib.load(tmp_path / "model.joblib")
    assert saved["params"] == {**SMALL_PARAMS, "max_depth": 2, "n_estimators": 5}
    assert saved["model"].get_params()["n_estimators"] == 5


def test_second_equal_model_is_challenger(fixed_db, tmp_path, mlflow_store):
    db, _ = fixed_db
    train(db, tmp_path)
    train(db, tmp_path)
    assert "@challenger" in last_run()["tags.registry"]
    assert str(alias_version("champion")) == "1" and str(alias_version("challenger")) == "2"
    assert last_run()["metrics.champion_r2"] == pytest.approx(last_run()["metrics.r2"])


def test_better_model_becomes_champion(fixed_db, tmp_path, mlflow_store, monkeypatch):
    db, _ = fixed_db
    monkeypatch.setattr(training, "MIN_R2", 0.0)                       # let the weak model through the gate
    train(db, tmp_path, "--param.max-depth", "1", "--param.n-estimators", "3")
    weak = last_run()
    train(db, tmp_path)
    strong = last_run()
    assert strong["metrics.r2"] > weak["metrics.r2"]
    assert strong["tags.registry"].startswith("v2 @champion")
    assert str(alias_version("champion")) == "2"


def test_quality_gate_rejects(fixed_db, tmp_path, mlflow_store, monkeypatch):
    db, _ = fixed_db
    monkeypatch.setattr(training, "MIN_R2", 1.01)
    train(db, tmp_path)
    assert "rejected" in last_run()["tags.registry"]
    assert alias_version("champion") is None
    assert MlflowClient().get_model_version(MODEL_NAME, "1").tags["validation"] == "rejected"


def test_no_promote(fixed_db, tmp_path, mlflow_store):
    db, _ = fixed_db
    train(db, tmp_path, "--no-promote")
    assert last_run()["tags.registry"] == "v1 registered" and alias_version("champion") is None


def test_calendar_feature_set(fixed_db, tmp_path, mlflow_store):
    '''Reduced model: lags + calendar only, logged and registered next to the full model, compared to the champion.'''
    db, _ = fixed_db
    train(db, tmp_path)                                                   # v1: full, champion
    full = mlflow.artifacts.load_dict(f"runs:/{last_run()['run_id']}/features.json")["features"]
    assert train(db, tmp_path, "--feature-set", "calendar") == 0           # v2: calendar
    run = last_run()
    assert run["tags.feature_set"] == "calendar" and run["params.feature_set"] == "calendar"
    assert run["tags.mlflow.runName"].startswith("xgb_calendar_")
    features = mlflow.artifacts.load_dict(f"runs:/{run['run_id']}/features.json")["features"]
    assert features == LAG_COLS + calendar_columns()                       # lags first, then calendar, nothing else
    assert len(features) < len(full) and run["params.n_features"] == str(len(features))
    assert mlflow.models.get_model_info(f"models:/{MODEL_NAME}/2").signature.inputs.input_names() == features
    client = MlflowClient()
    assert client.get_model_version(MODEL_NAME, "2").tags["feature_set"] == "calendar"
    assert client.get_model_version(MODEL_NAME, "1").tags["feature_set"] == "full"
    assert run["tags.registry"].startswith("v2 ") and "metrics.champion_r2" in run   # compared with the full champion


def test_calendar_default_local_copies_dont_overwrite_full(fixed_db, tmp_path, mlflow_store, monkeypatch):
    monkeypatch.setattr(training, "MODEL_OUTPUT", tmp_path / "model.joblib")
    monkeypatch.setattr(training, "METRIC_OUTPUT", tmp_path / "metrics.json")
    db, _ = fixed_db
    for feature_set in ("full", "calendar"):
        assert training.main(["--split", SPLIT, "--db", str(db), "--feature-set", feature_set,
                              "--model-out", str(training.MODEL_OUTPUT), "--metrics-out", str(training.METRIC_OUTPUT)]) == 0
    assert joblib.load(tmp_path / "model.joblib")["feature_set"] == "full"
    assert joblib.load(tmp_path / "model_calendar.joblib")["feature_set"] == "calendar"
    assert (tmp_path / "metrics_calendar.json").exists()


def test_main_with_postgresql_source(fixed_db, tmp_path, mlflow_store, monkeypatch):
    '''On Azure, describe_db() returns a postgresql:// URL (password hidden): logging the datasets must not fail.'''
    monkeypatch.setattr(training, "describe_db", lambda db: "postgresql://taxiadmin:***@postgres:5432/taxi?sslmode=disable")
    db, _ = fixed_db
    assert train(db, tmp_path) == 0
    assert last_run()["params.data_source"].startswith("postgresql://taxiadmin:***@")      # where the data came from, still logged
