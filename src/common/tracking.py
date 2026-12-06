import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

ROOT = Path(__file__).resolve().parents[2]                          # tp/  (this file: src/common/tracking.py)
DEFAULT_TRACKING_URI = f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}"
DEFAULT_ARTIFACT_ROOT = (ROOT / "data" / "mlartifacts").as_uri()

MODEL_NAME = "taxi_demand"                                         # registered model
ETL_EXPERIMENT = "taxi-etl"
TRAINING_EXPERIMENT = "taxi-training"
FORECAST_EXPERIMENT = "taxi-forecasting"


def setup_mlflow(experiment: str) -> str:
    '''
    Runs and registry in data/mlflow.db, artifacts in data/mlartifacts.
    MLFLOW_TRACKING_URI / MLFLOW_ARTIFACT_ROOT override them (Azure, tests).
    '''
    uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=os.getenv("MLFLOW_ARTIFACT_ROOT", DEFAULT_ARTIFACT_ROOT))
    mlflow.set_experiment(experiment)
    return uri


def numeric(d: dict) -> dict[str, float]:
    '''Entries of d that can be logged as metrics (numbers, not bool).'''
    return {k: float(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def alias_version(alias: str, name: str = MODEL_NAME) -> str | None:
    '''Version number behind models:/name@alias, or None if the alias doesn't exist yet.'''
    try:
        return MlflowClient().get_model_version_by_alias(name, alias).version
    except MlflowException:
        return None
