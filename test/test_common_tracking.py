'''common/tracking.py: setup_mlflow, numeric, alias_version (temporary MLflow store).'''
import mlflow

from common.tracking import DEFAULT_TRACKING_URI, alias_version, numeric, setup_mlflow


def test_numeric_keeps_numbers_only():
    d = {"a": 1, "b": 2.5, "c": True, "d": "x", "e": None, "f": [1]}
    assert numeric(d) == {"a": 1.0, "b": 2.5}


def test_default_tracking_uri_under_data():
    assert DEFAULT_TRACKING_URI.startswith("sqlite:///") and DEFAULT_TRACKING_URI.endswith("data/mlflow.db")


def test_setup_mlflow_uses_env_and_creates_experiment(mlflow_store):
    uri = setup_mlflow("unit-test")
    assert "mlflow.db" in uri and str(mlflow_store.as_posix()) in uri
    exp = mlflow.get_experiment_by_name("unit-test")
    assert exp is not None and exp.artifact_location.startswith((mlflow_store / "mlartifacts").as_uri())
    assert setup_mlflow("unit-test") == uri                     # second call reuses the experiment


def test_alias_version_missing_model(mlflow_store):
    setup_mlflow("unit-test")
    assert alias_version("champion") is None
