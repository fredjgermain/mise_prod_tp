'''
Data layer of the web UI (src/ui/app.py): read-only access to data/local.db and the MLflow store.

No Streamlit here (the tabs cache these functions with st.cache_data), no API call, no write:
every function only reads what etl_orchestration.py, training.py, forecasting.py and drift.py produced.
'''
import json
import os
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from common.ports import IRepository
from common.ingestor import Ingestor
from infra.factory import make_repository 
from common.tracking import DEFAULT_TRACKING_URI, FORECAST_EXPERIMENT, MODEL_NAME
from domain.sources import HOLIDAY_SOURCE, TAXI_SOURCE, WEATHER_SOURCE
from etl.quarantine import QUARANTINE_TABLE
from etl.report import REPORT_TABLE
from init_db import DEFAULT_DB

DRIFT_EXPERIMENT = "taxi-drift"                     # same name as in drift.py (not imported: it loads scipy and matplotlib)
SOURCES = {"taxi": TAXI_SOURCE, "weather": WEATHER_SOURCE, "holiday": HOLIDAY_SOURCE}
MLFLOW_UI = os.getenv("MLFLOW_UI_URL", "http://127.0.0.1:5000")
TAXI_STALE_DAYS = 75                                # TLC publishes ~2 months late; older than this: something is wrong
ALIAS_ORDER = {"champion": 0, "challenger": 1}


def connect_mlflow() -> str:
    '''Point MLflow at the project store (or MLFLOW_TRACKING_URI). Read only: no experiment is created.'''
    uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    return uri


def local_time(t: pd.Series) -> pd.Series:
    '''MLflow times are UTC: convert to the machine's time zone, without tz (to compare with local.db times).'''
    t = pd.to_datetime(t, utc=True)
    return t.dt.tz_convert(datetime.now().astimezone().tzinfo).dt.tz_localize(None)


def run_url(run) -> str:
    '''Link to a run in the MLflow UI (mlflow ui must be running).'''
    return f"{MLFLOW_UI}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}"


# CURATED DATA (local.db) ------------------------------------------------------
def curated(source: str, db: Path = DEFAULT_DB) -> pd.DataFrame:
    '''Curated table of a source ("taxi", "weather", "holiday"), sorted and validated.'''
    repo:IRepository = make_repository(db) 
    df, _ = Ingestor(repo, SOURCES[source]).ingest_curated()
    return df


def source_summary(db: Path = DEFAULT_DB) -> pd.DataFrame:
    '''One row per source: coverage, size, age of the last row, and the last ETL run of that source.'''
    reports = etl_reports(db)
    now = pd.Timestamp.now()
    rows = []
    for name, source in SOURCES.items():
        df = curated(name, db)
        t = df[source.time_field] if not df.empty else pd.Series(dtype="datetime64[ns]")
        last_run = reports[reports["pipeline_name"] == f"{name}_pipeline"].head(1)
        rows.append({
            "source": name,
            "first": t.min(), "last": t.max(), "rows": len(df),
            "age_days": (now - t.max()).total_seconds() / 86400 if len(t) else None,
            "last_etl": last_run["start_time"].iloc[0] if len(last_run) else None,
            "last_status": last_run["status"].iloc[0] if len(last_run) else None,
            "filled_ratio": filled_ratio(last_run.iloc[0]) if len(last_run) else None,
            "quarantined": int(last_run["n_quarantined"].iloc[0]) if len(last_run) else None,
        })
    return pd.DataFrame(rows)


def filled_ratio(report: pd.Series) -> float | None:
    '''Share of curated rows created by the transformer (same definition as etl_orchestration.log_report).'''
    return (report["n_curated"] - report["n_raw"]) / report["n_curated"] if report["n_curated"] else None


def _table(table: str, db: Path) -> pd.DataFrame:
    repo = make_repository(db)                      # SQLite file, or PostgreSQL when DATABASE_URL is set
    return pd.DataFrame(repo.read(table)) if repo.has_table(table) else pd.DataFrame()


def etl_reports(db: Path = DEFAULT_DB) -> pd.DataFrame:
    '''ETL history (etl_reports table), most recent first.'''
    df = _table(REPORT_TABLE, db)
    if df.empty:
        return pd.DataFrame(columns=["run_id", "pipeline_name", "start_time", "status", "n_curated", "n_raw", "n_quarantined"])
    for c in ("start_time", "end_time"):
        df[c] = pd.to_datetime(df[c])
    return df.sort_values("start_time", ascending=False).reset_index(drop=True)


def quarantined(db: Path = DEFAULT_DB) -> pd.DataFrame:
    '''Quarantined rows, with their run_id and error.'''
    return _table(QUARANTINE_TABLE, db)


# TAXI VIEWS -------------------------------------------------------------------
def taxi_daily(taxi: pd.DataFrame) -> pd.DataFrame:
    '''Daily totals (hourly is too dense to plot over years).'''
    return taxi.set_index("time")["Y"].resample("D").sum().rename("Y").reset_index()


def taxi_heatmap(taxi: pd.DataFrame) -> pd.DataFrame:
    '''Mean demand, hour (rows 0-23) x day of week (columns Mon..Sun).'''
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    pivot = taxi.pivot_table(index=taxi["time"].dt.hour, columns=taxi["time"].dt.day_of_week, values="Y", aggfunc="mean")
    pivot.index.name, pivot.columns.name = "hour", "day"
    return pivot.rename(columns=dict(enumerate(days)))


def taxi_monthly(taxi: pd.DataFrame) -> pd.DataFrame:
    '''Monthly totals: rows = month (1-12), columns = year, plus the change vs the previous year (%).'''
    monthly = taxi.set_index("time")["Y"].resample("MS").sum()
    pivot = monthly.groupby([monthly.index.month, monthly.index.year]).sum().unstack()
    pivot.index.name, pivot.columns.name = "month", "year"
    years = list(pivot.columns)
    for prev, cur in zip(years, years[1:]):
        pivot[f"{cur} vs {prev} (%)"] = (pivot[cur] / pivot[prev] - 1) * 100
    return pivot


# MODELS (registry) ------------------------------------------------------------
MODEL_METRICS = ["r2", "mae", "mae_pct", "rmse", "rmse_pct", "residual_mean", "residual_std", "ljung_box_p_lag24",
                 "train_r2", "train_mae", "r2_gap", "mae_ratio", "best_n_trees"]   # overfitting: missing before 2026-12-13


def models() -> pd.DataFrame:
    '''
    Every registered version of the model, champion first, then challenger, the others, rejected last.
    Columns: version, alias, validation, features, created, metrics, split, n_features, decision, run_id, url.
    features: the feature set, "full" or "calendar" (versions trained before the option: "full").
    '''
    connect_mlflow()
    client = MlflowClient()
    try:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        alias_of = {}                                   # search_model_versions doesn't fill .aliases: read them here
        for alias, version in client.get_registered_model(MODEL_NAME).aliases.items():
            alias_of.setdefault(int(version), []).append(alias)
    except MlflowException:
        versions = []
    rows = []
    for mv in versions:
        run = client.get_run(mv.run_id)
        aliases = alias_of.get(int(mv.version), [])
        validation = mv.tags.get("validation", "")
        rows.append({
            "version": int(mv.version),
            "alias": ", ".join(aliases),
            "validation": validation,
            "features": mv.tags.get("feature_set") or run.data.params.get("feature_set") or "full",
            "created": local_time(pd.Series(pd.to_datetime([mv.creation_timestamp], unit="ms"))).iloc[0],
            **{m: run.data.metrics.get(m) for m in MODEL_METRICS},
            "split": run.data.params.get("split"),
            "train_start": run.data.params.get("train_start"),
            "test_end": run.data.params.get("test_end"),
            "n_features": run.data.params.get("n_features"),
            "decision": run.data.tags.get("registry", ""),
            "run_id": mv.run_id,
            "url": run_url(run),
            "_order": (min((ALIAS_ORDER.get(a, 2) for a in aliases), default=2) if validation != "rejected" else 3,
                       -int(mv.version)),
        })
    if not rows:
        return pd.DataFrame(columns=["version", "alias", "validation", "features", "created", *MODEL_METRICS,
                                     "decision", "run_id"])
    return pd.DataFrame(rows).sort_values("_order").drop(columns="_order").reset_index(drop=True)


def champion_version() -> int | None:
    connect_mlflow()
    try:
        return int(MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version)
    except MlflowException:
        return None


def model_detail(run_id: str, top: int = 20) -> dict:
    '''Params, all metrics, top feature importances and the local paths of the figures of a training run
    (figure: test set, learning_curve: overfitting check; None when not logged, e.g. trained before 2026-12-13).'''
    connect_mlflow()
    run = MlflowClient().get_run(run_id)
    try:                                                # log_table writes {"columns": [...], "data": [[...], ...]}
        table = json.loads(Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="feature_importance.json")).read_text())
        importance = pd.DataFrame(table["data"], columns=table["columns"])
        importance = importance.sort_values("importance", ascending=False).head(top).reset_index(drop=True)
    except (MlflowException, OSError, KeyError):
        importance = pd.DataFrame(columns=["feature", "importance"])
    try:
        figure = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="figures/test_last_2_weeks.png")
    except (MlflowException, OSError):
        figure = None
    try:
        learning_curve = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="figures/learning_curve.png")
    except (MlflowException, OSError):
        learning_curve = None
    return {"params": dict(run.data.params), "metrics": dict(run.data.metrics),
            "importance": importance, "figure": figure, "learning_curve": learning_curve, "url": run_url(run)}


# FORECASTS --------------------------------------------------------------------
def forecast_runs() -> pd.DataFrame:
    '''Forecast runs (most recent first): run_id, start, model, model_version, last_realized, now, end, n_hours, realized_mae.'''
    connect_mlflow()
    try:
        runs = mlflow.search_runs(experiment_names=[FORECAST_EXPERIMENT], order_by=["start_time DESC"])
    except MlflowException:
        runs = pd.DataFrame()
    if runs.empty:
        return pd.DataFrame(columns=["run_id", "start", "model", "model_version", "last_realized", "now", "end", "n_hours"])
    col = lambda name: runs[name] if name in runs else None
    out = pd.DataFrame({
        "run_id": runs["run_id"],
        "start": local_time(runs["start_time"]),
        "model": col("tags.model"),
        "model_version": col("tags.model_version"),
        "last_realized": pd.to_datetime(col("params.last_realized")),
        "now": pd.to_datetime(col("params.now")),
        "end": pd.to_datetime(col("params.end")),
        "n_hours": col("metrics.n_hours"),
        "realized_mae": col("metrics.realized_mae"),            # written by drift.py once the hours are realized
    })
    return out.reset_index(drop=True)


def forecast(run_id: str) -> pd.DataFrame:
    '''The forecast of a run: time, Y_pred, upcoming.'''
    connect_mlflow()
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="forecast.csv")
    return pd.read_csv(path, parse_dates=["time"])


def forecast_view(taxi: pd.DataFrame, forecasted: pd.DataFrame, until: pd.Timestamp | None = None,
                  history_days: int = 7) -> pd.DataFrame:
    '''
    What the forecast chart shows: the last `history_days` of realized demand, then the forecast up to `until`
    (the slider), plus the realized values of forecast hours when they exist (to compare once TLC catches up).
    Columns: time, Y (realized or NaN), Y_pred (NaN on history).
    '''
    last = taxi["time"].max()
    history = taxi[taxi["time"] > last - pd.Timedelta(days=history_days)][["time", "Y"]]
    fc = forecasted if until is None else forecasted[forecasted["time"] <= until]
    fc = fc[["time", "Y_pred"]].merge(taxi[["time", "Y"]], on="time", how="left")
    return pd.concat([history, fc], ignore_index=True).sort_values("time").reset_index(drop=True)


def horizon_bounds(forecasted: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    '''Slider range: first and last forecast hour.'''
    return forecasted["time"].min(), forecasted["time"].max()


# DRIFT ------------------------------------------------------------------------
def drift_runs() -> pd.DataFrame:
    '''Drift runs (oldest first) with their shares, verdicts and per-column scores.'''
    connect_mlflow()
    try:
        runs = mlflow.search_runs(experiment_names=[DRIFT_EXPERIMENT], order_by=["start_time ASC"])
    except MlflowException:
        return pd.DataFrame()
    if runs.empty:
        return runs
    keep = ["run_id", "start_time"] + [c for c in runs.columns if c.startswith("metrics.")]
    runs = runs[keep].rename(columns=lambda c: c.removeprefix("metrics."))
    runs["start_time"] = local_time(runs["start_time"])
    return runs


# STATUS (home tiles + health banner) ------------------------------------------
def status(db: Path = DEFAULT_DB) -> dict:
    '''
    Everything the home page and the health banner need, in one call:
    sources (source_summary), champion (row of models() or None), last_forecast (row of forecast_runs() or None),
    warnings (list of str, empty when everything is fine).
    '''
    sources = source_summary(db)
    registry = models()
    champion = registry[registry["alias"].str.contains("champion")].head(1)
    champion = champion.iloc[0] if len(champion) else None
    runs = forecast_runs()
    last_forecast = runs.iloc[0] if len(runs) else None

    warnings = []
    if champion is None:
        warnings.append("No @champion model: run training.py (forecasting.py needs one).")
    if last_forecast is None:
        warnings.append("No forecast yet: run forecasting.py.")
    else:
        if champion is not None and str(last_forecast["model_version"]) != str(champion["version"]):
            warnings.append(f"The last forecast used v{last_forecast['model_version']}, "
                            f"the champion is v{champion['version']}: run forecasting.py again.")
        last_etl = sources["last_etl"].dropna().max()
        if pd.notna(last_etl) and last_forecast["start"] < last_etl:
            warnings.append("The last forecast is older than the last ETL run: run forecasting.py again.")
    taxi = sources[sources["source"] == "taxi"].iloc[0]
    if taxi["age_days"] is not None and taxi["age_days"] > TAXI_STALE_DAYS:
        warnings.append(f"Taxi data is {taxi['age_days']:.0f} days old (TLC is usually ~2 months late): check the ETL.")
    for _, s in sources[sources["last_status"] == "failed"].iterrows():
        warnings.append(f"The last {s['source']} ETL run failed: see the ETL history.")
    return {"sources": sources, "champion": champion, "last_forecast": last_forecast, "warnings": warnings}
