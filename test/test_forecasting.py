'''forecasting.py: load() and main() from the registry or a joblib file (temporary DB and MLflow store, no network).'''
import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest

import forecasting
import training
from common.tracking import MODEL_NAME
from conftest import build_db, make_holiday, make_taxi, make_weather, with_fetchers
from domain.feature_engineering import LAG_COLS

SMALL_PARAMS = {"max_depth": 3, "learning_rate": 0.3, "n_estimators": 30}
HORIZON = 24


@pytest.fixture
def trained(recent_db, tmp_path, mlflow_store, monkeypatch):
    '''recent_db + one trained model: v1 @champion in the registry, and model.joblib. Returns (db, taxi_df, joblib path).'''
    db, taxi_df = recent_db
    monkeypatch.setattr(training, "DEFAULT_PARAMS", SMALL_PARAMS)
    split = (taxi_df["time"].max() - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    model_out = tmp_path / "model.joblib"
    assert training.main(["--split", split, "--db", str(db), "--model-out", str(model_out),
                          "--metrics-out", str(tmp_path / "metrics.json")]) == 0
    return db, taxi_df, model_out


def forecast_runs() -> pd.DataFrame:
    return mlflow.search_runs(experiment_names=["taxi-forecasting"], order_by=["start_time DESC"])


def logged_forecast(run_id: str) -> pd.DataFrame:
    return pd.read_csv(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="forecast.csv"), parse_dates=["time"])


# load -------------------------------------------------------------------------
def test_load_registry_and_joblib_give_same_features(trained):
    _, _, model_out = trained
    m1, f1, v1 = forecasting.load(f"models:/{MODEL_NAME}@champion")
    m2, f2, v2 = forecasting.load(str(model_out))
    assert f1 == f2 and f1[:len(LAG_COLS)] == LAG_COLS
    assert str(v1) == "1" and v2 is None
    X = np.zeros((1, len(f1)))
    assert m1.predict(X) == pytest.approx(m2.predict(X))


def test_load_by_version_has_no_alias_version(trained):
    _, features, version = forecasting.load(f"models:/{MODEL_NAME}/1")
    assert version is None and len(features) > len(LAG_COLS)


# main -------------------------------------------------------------------------
def test_main_registry_logs_forecast(trained):
    db, taxi_df, _ = trained
    assert forecasting.main(["--db", str(db), "--horizon", str(HORIZON), "--no-fetch-future"]) == 0
    run = forecast_runs().iloc[0]
    assert run["tags.stage"] == "forecasting" and run["tags.model_version"] == "1"
    assert run["tags.model"] == f"models:/{MODEL_NAME}@champion"

    df = logged_forecast(run["run_id"])
    now = pd.Timestamp.now().floor("h")
    assert df["time"].min() == taxi_df["time"].max() + pd.Timedelta(hours=1)     # starts right after the data
    assert df["time"].max() == now + pd.Timedelta(hours=HORIZON)
    assert df["time"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert (df["Y_pred"] >= 0).all() and df["Y_pred"].dtype.kind == "i"
    assert df["upcoming"].sum() == HORIZON + 1 and run["metrics.n_upcoming"] == HORIZON + 1
    assert df["Y_pred"].between(taxi_df["Y"].min() - 20, taxi_df["Y"].max() + 20).all()   # plausible values


def test_main_joblib_without_log(trained):
    db, _, model_out = trained
    assert forecasting.main(["--db", str(db), "--model", str(model_out), "--horizon", "5", "--no-fetch-future", "--no-log"]) == 0
    assert forecast_runs().empty


def test_main_fetches_future_beyond_stored_exog(trained, monkeypatch):
    '''recent_db stores exog 10 days ahead; a 12-day horizon fetches the last days with the future fetchers.'''
    db, _, model_out = trained
    calls = []

    def fake_weather(interval):
        calls.append(interval)
        return make_weather(pd.Timestamp(interval.lower), pd.Timestamp(interval.upper))

    monkeypatch.setattr(forecasting, "WEATHER_SOURCE", with_fetchers(forecasting.WEATHER_SOURCE, future_fetcher=fake_weather))
    monkeypatch.setattr(forecasting, "HOLIDAY_SOURCE", with_fetchers(
        forecasting.HOLIDAY_SOURCE, future_fetcher=lambda i: make_holiday(i.lower, i.upper).query("holiday != ''")))
    assert forecasting.main(["--db", str(db), "--model", str(model_out), "--horizon", str(24 * 12)]) == 0
    assert len(calls) == 1 and pd.Timestamp(calls[0].lower) == pd.Timestamp.now().normalize() + pd.Timedelta(days=11)
    df = logged_forecast(forecast_runs().iloc[0]["run_id"])
    assert df["time"].max() == pd.Timestamp.now().floor("h") + pd.Timedelta(hours=24 * 12)


def test_main_rejects_model_with_other_features(trained, tmp_path):
    db, _, model_out = trained
    saved = joblib.load(model_out)
    joblib.dump(saved | {"features": saved["features"][::-1]}, tmp_path / "reversed.joblib")
    with pytest.raises(ValueError, match="features don't match"):
        forecasting.main(["--db", str(db), "--model", str(tmp_path / "reversed.joblib"), "--horizon", "5",
                          "--no-fetch-future", "--no-log"])


def test_main_missing_exog_raises(trained):
    '''Issue 8: 12 days ahead with only 10 days of stored weather must fail, not end the forecast early.'''
    db, _, model_out = trained
    with pytest.raises(ValueError, match="exogenous features missing"):
        forecasting.main(["--db", str(db), "--model", str(model_out), "--horizon", str(24 * 12), "--no-fetch-future", "--no-log"])


def test_main_with_calendar_model(trained):
    '''The reduced model (lags + calendar) forecasts with the same code: its signature selects its columns.'''
    db, taxi_df, _ = trained
    split = (taxi_df["time"].max() - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    assert training.main(["--split", split, "--db", str(db), "--feature-set", "calendar", "--no-promote"]) == 0
    _, features, _ = forecasting.load(f"models:/{MODEL_NAME}/2")
    assert len(features) < len(forecasting.load(f"models:/{MODEL_NAME}/1")[1])
    assert forecasting.main(["--db", str(db), "--model", f"models:/{MODEL_NAME}/2", "--horizon", "5",
                             "--no-fetch-future", "--no-log"]) == 0


def test_main_without_champion_fails(recent_db, mlflow_store):
    db, _ = recent_db
    with pytest.raises(Exception):
        forecasting.main(["--db", str(db), "--horizon", "5", "--no-fetch-future", "--no-log"])


def test_main_taxi_ending_mid_day(trained, tmp_path):
    _, _, model_out = trained
    end = pd.Timestamp.now().normalize() - pd.Timedelta(hours=7)          # yesterday 17:00
    taxi_df = make_taxi(end - pd.Timedelta(hours=24 * 60 - 1), 24 * 60)
    db = build_db(tmp_path / "midday.db", taxi_df, pd.Timestamp.now().normalize() + pd.Timedelta(days=10))
    forecasting.main(["--db", str(db), "--model", str(model_out), "--horizon", "5", "--no-fetch-future"])
    df = logged_forecast(forecast_runs().iloc[0]["run_id"])
    assert df["time"].min() == end + pd.Timedelta(hours=1)
