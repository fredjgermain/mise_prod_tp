'''training.py: main() end to end on synthetic data, MLflow run content, registry promotion (temporary store).'''
import json

import joblib
import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

import training
from common.tracking import MODEL_NAME, alias_version
from domain.feature_engineering import LAG_COLS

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
    assert {"metrics.json", "features.json", "feature_importance.json", "figures"} <= artifacts
    features = mlflow.artifacts.load_dict(f"runs:/{run['run_id']}/features.json")["features"]
    signature = mlflow.models.get_model_info(f"models:/{MODEL_NAME}@champion").signature.inputs.input_names()
    assert signature == features and features[:len(LAG_COLS)] == LAG_COLS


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


def test_main_with_postgresql_source(fixed_db, tmp_path, mlflow_store, monkeypatch):
    '''On Azure, describe_db() returns a postgresql:// URL (password hidden): logging the datasets must not fail.'''
    monkeypatch.setattr(training, "describe_db", lambda db: "postgresql://taxiadmin:***@postgres:5432/taxi?sslmode=disable")
    db, _ = fixed_db
    assert train(db, tmp_path) == 0
    assert last_run()["params.data_source"].startswith("postgresql://taxiadmin:***@")      # where the data came from, still logged
