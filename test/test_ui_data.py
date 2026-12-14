'''
src/ui/data.py: the read-only data layer of the web UI.

- Pure views (taxi_daily, forecast_view...) on small frames.
- local.db readers on temporary SQLite files (conftest: fixed_db, recent_db).
- MLflow readers on a temporary store, filled directly with MlflowClient (fast, fixed run times).
- One end-to-end test with the real training.py and forecasting.py, to check that data.py reads
  what the scripts actually log.
'''
import hashlib
import json
from datetime import datetime

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

import forecasting
import training
from common.tracking import FORECAST_EXPERIMENT, MODEL_NAME, TRAINING_EXPERIMENT
from conftest import make_taxi
from etl.pipeline import to_records
from etl.quarantine import QUARANTINE_PK, QUARANTINE_TABLE, QuarantineSchema
from etl.report import REPORT_PK, REPORT_TABLE, ETLReportSchema
from infra.local_repository import LocalRepository
from ui import data


# HELPERS ----------------------------------------------------------------------
def ms(days_ago: float) -> int:
    '''Epoch milliseconds, `days_ago` days before now (MLflow run times).'''
    return int((datetime.now().timestamp() - days_ago * 86400) * 1000)


def log_run(experiment: str, days_ago: float = 0, params=None, metrics=None, tags=None, texts=None) -> str:
    '''A finished MLflow run with a fixed start time. texts: {artifact path: content}. Returns the run id.'''
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else client.create_experiment(experiment)
    run = client.create_run(exp_id, start_time=ms(days_ago), tags=tags or {})
    rid = run.info.run_id
    for k, v in (params or {}).items():
        client.log_param(rid, k, v)
    for k, v in (metrics or {}).items():
        client.log_metric(rid, k, v)
    for path, content in (texts or {}).items():
        client.log_text(rid, content, path)
    client.set_terminated(rid)
    return rid


def register(run_id: str, validation: str = "passed", aliases=(), feature_set: str | None = None) -> int:
    '''Register a version pointing at the run (no real model needed to read the registry).'''
    client = MlflowClient()
    if not client.search_registered_models(f"name='{MODEL_NAME}'"):
        client.create_registered_model(MODEL_NAME)
    tags = {"validation": validation} | ({"feature_set": feature_set} if feature_set else {})
    mv = client.create_model_version(MODEL_NAME, source=f"runs:/{run_id}/model", run_id=run_id, tags=tags)
    for alias in aliases:
        client.set_registered_model_alias(MODEL_NAME, alias, mv.version)
    return int(mv.version)


def training_run(r2: float = 0.9, days_ago: float = 1, residual_std: float = 5.0) -> str:
    return log_run(TRAINING_EXPERIMENT, days_ago,
                   params={"split": "2026-02-15", "n_features": "40"},
                   metrics={"r2": r2, "mae": 4.0, "residual_std": residual_std},
                   tags={"registry": "test"})


def forecast_csv(start, hours: int, value: int = 50) -> str:
    times = pd.date_range(pd.Timestamp(start), periods=hours, freq="h")
    return pd.DataFrame({"time": times, "Y_pred": value, "upcoming": False}).to_csv(index=False)


def forecast_run(version: str = "1", days_ago: float = 0, start="2026-03-02", hours: int = 24, metrics=None) -> str:
    end = pd.Timestamp(start) + pd.Timedelta(hours=hours - 1)
    return log_run(FORECAST_EXPERIMENT, days_ago,
                   params={"last_realized": str(pd.Timestamp(start) - pd.Timedelta(hours=1)), "now": str(end), "end": str(end)},
                   metrics={"n_hours": hours, **(metrics or {})},
                   tags={"model": f"models:/{MODEL_NAME}@champion", "model_version": version},
                   texts={"forecast.csv": forecast_csv(start, hours)})


def report_row(source: str, start, status: str = "success", n_raw: int = 90, n_curated: int = 100,
               n_quarantined: int = 0) -> dict:
    start = pd.Timestamp(start)
    return {
        "run_id": f"{source}-{start.isoformat()}", "pipeline_name": f"{source}_pipeline",
        "interval": "[2026-01-01T00:00:00,2026-03-01T00:00:00]",
        "start_time": start, "end_time": start + pd.Timedelta(seconds=5), "duration_s": 5.0,
        "n_fetched": n_raw, "n_raw": n_raw, "n_curated": n_curated, "n_quarantined": n_quarantined,
        "time_field": "time", "time_delta": "1h", "raw_table": "raw", "curated_table": "curated",
        "quarantine_table": QUARANTINE_TABLE, "raw_schema": "RawSchema", "curated_schema": "CuratedSchema",
        "status": status,
        "error_type": "ValueError" if status == "failed" else None,
        "error": "boom" if status == "failed" else None,
    }


def save_reports(db, rows: list[dict]) -> None:
    repo = LocalRepository(str(db))
    repo.create_table(REPORT_TABLE, ETLReportSchema, [REPORT_PK])
    repo.upsert(REPORT_TABLE, to_records(pd.DataFrame(rows)))


def digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# SETUP HELPERS ----------------------------------------------------------------
def test_connect_mlflow_uses_env(mlflow_store):
    assert data.connect_mlflow() == mlflow.get_tracking_uri()
    assert "mlflow.db" in data.connect_mlflow() and str(mlflow_store.name) in data.connect_mlflow()


def test_local_time_converts_utc_to_naive_local():
    utc = pd.Series(pd.to_datetime(["2026-06-01 12:00", "2026-12-01 12:00"]))
    out = data.local_time(utc)
    tz = datetime.now().astimezone().tzinfo
    expected = pd.to_datetime(utc, utc=True).dt.tz_convert(tz).dt.tz_localize(None)
    assert out.dt.tz is None and out.equals(expected)


def test_local_time_accepts_epoch_like_mlflow_start_time():
    t = pd.Series([pd.Timestamp("2026-01-01 00:00", tz="UTC")])
    assert data.local_time(t).dt.tz is None


def test_run_url(mlflow_store, monkeypatch):
    monkeypatch.setattr(data, "MLFLOW_UI", "http://mlflow.test:5000")
    rid = log_run("some-experiment")
    run = MlflowClient().get_run(rid)
    assert data.run_url(run) == f"http://mlflow.test:5000/#/experiments/{run.info.experiment_id}/runs/{rid}"


# PURE VIEWS -------------------------------------------------------------------
def test_taxi_daily_sums_each_day():
    taxi = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=72, freq="h"), "Y": 2})
    daily = data.taxi_daily(taxi)
    assert list(daily.columns) == ["time", "Y"] and len(daily) == 3
    assert (daily["Y"] == 48).all()


def test_taxi_heatmap_hour_by_weekday():
    taxi = make_taxi("2026-01-05", 24 * 14)                    # a Monday, 2 full weeks
    heat = data.taxi_heatmap(taxi)
    assert heat.shape == (24, 7) and list(heat.columns) == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert heat.index.name == "hour" and heat.columns.name == "day"
    monday_8h = taxi[(taxi["time"].dt.day_of_week == 0) & (taxi["time"].dt.hour == 8)]["Y"].mean()
    assert heat.loc[8, "Mon"] == pytest.approx(monday_8h)


def test_taxi_monthly_totals_and_year_over_year():
    times = pd.date_range("2025-01-01", "2026-02-28 23:00", freq="h")
    taxi = pd.DataFrame({"time": times, "Y": np.where(times.year == 2026, 2, 1)})
    monthly = data.taxi_monthly(taxi)
    assert monthly.index.name == "month" and monthly.columns.name == "year"
    assert monthly.loc[1, 2025] == 31 * 24 and monthly.loc[1, 2026] == 31 * 24 * 2
    assert monthly.loc[1, "2026 vs 2025 (%)"] == pytest.approx(100)
    assert pd.isna(monthly.loc[3, 2026]) and pd.isna(monthly.loc[3, "2026 vs 2025 (%)"])


def test_taxi_monthly_single_year_has_no_change_column():
    taxi = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=48, freq="h"), "Y": 1})
    assert not any("vs" in str(c) for c in data.taxi_monthly(taxi).columns)


@pytest.mark.parametrize("n_raw, n_curated, expected", [(90, 100, 0.1), (100, 100, 0.0), (0, 0, None)])
def test_filled_ratio(n_raw, n_curated, expected):
    ratio = data.filled_ratio(pd.Series({"n_raw": n_raw, "n_curated": n_curated}))
    assert ratio == (pytest.approx(expected) if expected is not None else None)


def forecast_frames():
    taxi = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=24 * 10, freq="h"), "Y": 10})
    fc = pd.DataFrame({"time": pd.date_range("2026-01-11", periods=48, freq="h"), "Y_pred": 20})
    return taxi, fc


def test_forecast_view_history_then_forecast():
    taxi, fc = forecast_frames()
    view = data.forecast_view(taxi, fc, history_days=2)
    history, future = view[view["Y_pred"].isna()], view[view["Y_pred"].notna()]
    assert len(history) == 48 and history["time"].min() == pd.Timestamp("2026-01-09")
    assert len(future) == 48 and future["Y"].isna().all()          # not realized yet
    assert view["time"].is_monotonic_increasing


def test_forecast_view_until_cuts_the_forecast():
    taxi, fc = forecast_frames()
    view = data.forecast_view(taxi, fc, until=pd.Timestamp("2026-01-11 05:00"), history_days=1)
    assert view["Y_pred"].notna().sum() == 6 and view["time"].max() == pd.Timestamp("2026-01-11 05:00")


def test_forecast_view_adds_realized_values_of_forecast_hours():
    taxi, fc = forecast_frames()
    fc = fc.assign(time=fc["time"] - pd.Timedelta(days=1))          # first 24 forecast hours are realized
    view = data.forecast_view(taxi, fc, history_days=1)
    future = view[view["Y_pred"].notna()]
    assert future["Y"].notna().sum() == 24 and (future["Y"].dropna() == 10).all()


def test_horizon_bounds():
    _, fc = forecast_frames()
    assert data.horizon_bounds(fc) == (pd.Timestamp("2026-01-11"), pd.Timestamp("2026-01-12 23:00"))


# LOCAL.DB ---------------------------------------------------------------------
def test_curated_reads_each_source(fixed_db):
    db, taxi_df = fixed_db
    taxi = data.curated("taxi", db)
    assert len(taxi) == len(taxi_df) and taxi["time"].is_monotonic_increasing
    assert taxi["Y"].sum() == taxi_df["Y"].sum()
    assert len(data.curated("weather", db)) == 60 and len(data.curated("holiday", db)) == 60


def test_curated_unknown_source(fixed_db):
    with pytest.raises(KeyError):
        data.curated("trains", fixed_db[0])


def test_etl_reports_without_table(fixed_db):
    reports = data.etl_reports(fixed_db[0])
    assert reports.empty and {"pipeline_name", "start_time", "status"} <= set(reports.columns)


def test_etl_reports_most_recent_first(fixed_db):
    db, _ = fixed_db
    save_reports(db, [report_row("taxi", "2026-03-01 06:00"), report_row("taxi", "2026-03-03 06:00"),
                      report_row("weather", "2026-03-02 06:00", status="failed")])
    reports = data.etl_reports(db)
    assert list(reports["start_time"]) == [pd.Timestamp(f"2026-03-0{d} 06:00") for d in (3, 2, 1)]
    assert pd.api.types.is_datetime64_any_dtype(reports["start_time"])
    assert pd.api.types.is_datetime64_any_dtype(reports["end_time"])
    assert reports.loc[1, "status"] == "failed" and reports.loc[1, "error"] == "boom"


def test_quarantined(fixed_db):
    db, _ = fixed_db
    assert data.quarantined(db).empty
    repo = LocalRepository(str(db))
    repo.create_table(QUARANTINE_TABLE, QuarantineSchema, [QUARANTINE_PK])
    repo.upsert(QUARANTINE_TABLE, [{"qid": "q1", "run_id": "r1", "payload": json.dumps({"Y": -1}), "error": "Y < 0"}])
    q = data.quarantined(db)
    assert len(q) == 1 and q.loc[0, "error"] == "Y < 0" and q.loc[0, "run_id"] == "r1"


def test_source_summary_without_reports(fixed_db):
    db, taxi_df = fixed_db
    summary = data.source_summary(db).set_index("source")
    assert list(summary.index) == ["taxi", "weather", "holiday"]
    assert summary.loc["taxi", "rows"] == len(taxi_df)
    assert summary.loc["taxi", "first"] == taxi_df["time"].min() and summary.loc["taxi", "last"] == taxi_df["time"].max()
    expected_age = (pd.Timestamp.now() - taxi_df["time"].max()).total_seconds() / 86400
    assert summary.loc["taxi", "age_days"] == pytest.approx(expected_age, abs=0.01)
    assert summary["last_etl"].isna().all() and summary["last_status"].isna().all()


def test_source_summary_uses_last_report_of_each_source(fixed_db):
    db, _ = fixed_db
    save_reports(db, [report_row("taxi", "2026-03-01 06:00", n_quarantined=7),
                      report_row("taxi", "2026-03-02 06:00", n_raw=80, n_curated=100, n_quarantined=2),
                      report_row("weather", "2026-03-02 07:00", status="failed")])
    summary = data.source_summary(db).set_index("source")
    taxi = summary.loc["taxi"]
    assert taxi["last_etl"] == pd.Timestamp("2026-03-02 06:00") and taxi["last_status"] == "success"
    assert taxi["filled_ratio"] == pytest.approx(0.2) and taxi["quarantined"] == 2
    assert summary.loc["weather", "last_status"] == "failed"
    assert pd.isna(summary.loc["holiday", "last_etl"])


# MLFLOW: REGISTRY -------------------------------------------------------------
def test_models_empty_store(mlflow_store):
    registry = data.models()
    assert registry.empty and {"version", "alias", "features", "r2"} <= set(registry.columns)
    assert data.champion_version() is None


def test_models_order_and_columns(mlflow_store):
    register(training_run(r2=0.5), validation="rejected")              # v1
    register(training_run(r2=0.93), aliases=["champion"])              # v2
    register(training_run(r2=0.91), aliases=["challenger"])            # v3
    register(training_run(r2=0.90))                                    # v4, no alias
    registry = data.models()
    assert list(registry["version"]) == [2, 3, 4, 1]                   # champion, challenger, others, rejected
    assert list(registry["alias"]) == ["champion", "challenger", "", ""]
    assert registry.loc[0, "r2"] == pytest.approx(0.93) and registry.loc[3, "validation"] == "rejected"
    assert registry.loc[0, "split"] == "2026-02-15" and registry.loc[0, "decision"] == "test"
    assert registry["created"].dt.tz is None
    assert registry["url"].str.contains("/#/experiments/").all()
    assert data.champion_version() == 2


def test_models_overfitting_columns(mlflow_store):
    register(training_run())                                          # v1: trained before the check
    rid = training_run()
    with mlflow.start_run(run_id=rid):
        mlflow.log_metrics({"train_r2": 0.97, "r2_gap": 0.07, "mae_ratio": 1.4, "best_n_trees": 650})
    register(rid)                                                     # v2
    registry = data.models().set_index("version")
    assert registry.loc[2, "train_r2"] == pytest.approx(0.97) and registry.loc[2, "mae_ratio"] == pytest.approx(1.4)
    assert pd.isna(registry.loc[1, "train_r2"]) and pd.isna(registry.loc[1, "mae_ratio"])


def test_models_feature_set_column(mlflow_store):
    register(training_run(r2=0.93), aliases=["champion"], feature_set="full")
    register(training_run(r2=0.90), aliases=["challenger"], feature_set="calendar")
    register(training_run(r2=0.91))                                    # trained before the option: full
    registry = data.models().set_index("version")
    assert registry.loc[1, "features"] == "full" and registry.loc[2, "features"] == "calendar"
    assert registry.loc[3, "features"] == "full"


def test_models_two_aliases_on_one_version(mlflow_store):
    register(training_run(), aliases=["champion", "challenger"])
    assert set(data.models().loc[0, "alias"].split(", ")) == {"champion", "challenger"}


def test_model_detail_reads_importance_and_figure(mlflow_store):
    importance = pd.DataFrame({"feature": [f"f{i}" for i in range(30)], "importance": np.arange(30) / 100})
    rid = training_run()
    with mlflow.start_run(run_id=rid):
        mlflow.log_table(importance, "feature_importance.json")
        mlflow.log_text("not really a png", "figures/test_last_2_weeks.png")
        mlflow.log_text("not really a png", "figures/learning_curve.png")
    detail = data.model_detail(rid, top=5)
    assert detail["learning_curve"].endswith("learning_curve.png")
    assert list(detail["importance"]["feature"]) == ["f29", "f28", "f27", "f26", "f25"]
    assert detail["figure"] is not None and detail["figure"].endswith("test_last_2_weeks.png")
    assert detail["params"]["split"] == "2026-02-15" and detail["metrics"]["r2"] == pytest.approx(0.9)
    assert rid in detail["url"]


def test_model_detail_without_artifacts(mlflow_store):
    detail = data.model_detail(training_run())
    assert detail["importance"].empty and list(detail["importance"].columns) == ["feature", "importance"]
    assert detail["figure"] is None and detail["learning_curve"] is None      # e.g. trained before the overfitting check


# MLFLOW: FORECASTS AND DRIFT --------------------------------------------------
def test_forecast_runs_empty_store(mlflow_store):
    runs = data.forecast_runs()
    assert runs.empty and {"run_id", "model_version", "end"} <= set(runs.columns)


def test_forecast_runs_most_recent_first_with_parsed_times(mlflow_store):
    old = forecast_run(version="1", days_ago=2)
    new = forecast_run(version="2", days_ago=1, metrics={"realized_mae": 3.5})
    runs = data.forecast_runs()
    assert list(runs["run_id"]) == [new, old] and list(runs["model_version"]) == ["2", "1"]
    assert runs["start"].dt.tz is None and runs.loc[0, "start"] > runs.loc[1, "start"]
    assert runs.loc[0, "end"] == pd.Timestamp("2026-03-02 23:00")
    assert runs.loc[0, "last_realized"] == pd.Timestamp("2026-03-01 23:00")
    assert runs.loc[0, "n_hours"] == 24 and runs.loc[0, "realized_mae"] == pytest.approx(3.5)
    assert pd.isna(runs.loc[1, "realized_mae"])


def test_forecast_reads_the_csv(mlflow_store):
    fc = data.forecast(forecast_run(hours=12))
    assert len(fc) == 12 and pd.api.types.is_datetime64_any_dtype(fc["time"])
    assert {"time", "Y_pred", "upcoming"} <= set(fc.columns)


def test_drift_runs(mlflow_store):
    assert data.drift_runs().empty
    first = log_run(data.DRIFT_EXPERIMENT, days_ago=2, metrics={"target_drift_share": 0.0, "target_drift_detected": 0})
    second = log_run(data.DRIFT_EXPERIMENT, days_ago=1, metrics={"target_drift_share": 1.0, "target_drift_detected": 1})
    runs = data.drift_runs()
    assert list(runs["run_id"]) == [first, second]                      # oldest first (charts over time)
    assert {"target_drift_share", "target_drift_detected"} <= set(runs.columns)
    assert not any(c.startswith("metrics.") for c in runs.columns) and runs["start_time"].dt.tz is None


def test_drift_experiment_name_matches_drift_py():
    import drift
    assert data.DRIFT_EXPERIMENT == drift.DRIFT_EXPERIMENT


# STATUS (home tiles + health banner) ------------------------------------------
def test_status_empty_store_warns(recent_db, mlflow_store):
    db, _ = recent_db
    s = data.status(db)
    assert s["champion"] is None and s["last_forecast"] is None
    assert any("No @champion" in w for w in s["warnings"]) and any("No forecast" in w for w in s["warnings"])
    assert not any("days old" in w for w in s["warnings"])                # recent_db ends yesterday


def test_status_all_good(recent_db, mlflow_store):
    db, _ = recent_db
    save_reports(db, [report_row("taxi", pd.Timestamp.now() - pd.Timedelta(days=2))])
    register(training_run(), aliases=["champion"])
    forecast_run(version="1", days_ago=1)                                 # after the last ETL
    s = data.status(db)
    assert s["warnings"] == []
    assert s["champion"]["version"] == 1 and s["last_forecast"]["model_version"] == "1"


def test_status_forecast_from_another_version(recent_db, mlflow_store):
    db, _ = recent_db
    register(training_run())
    register(training_run(), aliases=["champion"])                       # v2
    forecast_run(version="1")
    assert any("used v1, the champion is v2" in w for w in data.status(db)["warnings"])


def test_status_forecast_older_than_last_etl(recent_db, mlflow_store):
    db, _ = recent_db
    register(training_run(), aliases=["champion"])
    forecast_run(version="1", days_ago=2)
    save_reports(db, [report_row("weather", pd.Timestamp.now() - pd.Timedelta(days=1))])
    assert any("older than the last ETL" in w for w in data.status(db)["warnings"])


def test_status_old_taxi_and_failed_etl(fixed_db, mlflow_store):
    db, _ = fixed_db                                                      # taxi ends 2026-03-01
    save_reports(db, [report_row("holiday", "2026-03-02 06:00", status="failed")])
    warnings = data.status(db)["warnings"]
    if (pd.Timestamp.now() - pd.Timestamp("2026-03-01")).days > data.TAXI_STALE_DAYS:
        assert any("Taxi data is" in w and "days old" in w for w in warnings)
    assert any("last holiday ETL run failed" in w for w in warnings)


# READ ONLY ----------------------------------------------------------------------
def test_readers_write_nothing(fixed_db, mlflow_store):
    '''No reader creates an MLflow experiment or changes local.db (the UI must stay read only).'''
    db, _ = fixed_db
    before_db = digest(db)
    before_exp = {e.name for e in MlflowClient().search_experiments()}
    data.status(db)
    data.etl_reports(db), data.quarantined(db), data.drift_runs(), data.champion_version()
    assert digest(db) == before_db
    assert {e.name for e in MlflowClient().search_experiments()} == before_exp


# END TO END: what the real scripts log ----------------------------------------
def test_reads_what_training_and_forecasting_log(recent_db, tmp_path, mlflow_store, monkeypatch):
    db, taxi_df = recent_db
    monkeypatch.setattr(training, "DEFAULT_PARAMS", {"max_depth": 3, "learning_rate": 0.3, "n_estimators": 30})
    split = (taxi_df["time"].max() - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    assert training.main(["--split", split, "--db", str(db), "--model-out", str(tmp_path / "model.joblib"),
                          "--metrics-out", str(tmp_path / "metrics.json")]) == 0
    assert forecasting.main(["--db", str(db), "--horizon", "0", "--no-fetch-future"]) == 0

    registry = data.models()
    assert list(registry["version"]) == [1] and registry.loc[0, "alias"] == "champion"
    assert registry.loc[0, "r2"] > 0 and pd.notna(registry.loc[0, "residual_std"])
    assert registry.loc[0, "split"].startswith(split)

    detail = data.model_detail(registry.loc[0, "run_id"])
    assert len(detail["importance"]) == 20 and detail["figure"] is not None

    runs = data.forecast_runs()
    assert len(runs) == 1 and runs.loc[0, "model_version"] == "1"
    assert runs.loc[0, "last_realized"] == taxi_df["time"].max()
    fc = data.forecast(runs.loc[0, "run_id"])
    assert fc["time"].min() == taxi_df["time"].max() + pd.Timedelta(hours=1)
    assert data.horizon_bounds(fc)[1] == runs.loc[0, "end"]

    s = data.status(db)
    assert s["warnings"] == [] and s["champion"]["version"] == 1
