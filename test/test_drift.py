'''drift.py: scores, reports, windows, performance, and main() (temporary DB and MLflow store).'''
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from scipy import stats

import drift
from conftest import build_db, make_taxi

rng = np.random.default_rng(0)


# scores -----------------------------------------------------------------------
def test_ks_score_is_p_value():
    a, b = rng.normal(0, 1, 500), rng.normal(0, 1, 500)
    assert drift.column_score(a, b, "ks") == pytest.approx(stats.ks_2samp(a, b).pvalue)
    assert drift.column_score(a, a + 3, "ks") < 0.001


def test_wasserstein_score_is_normed_by_reference_std():
    a = rng.normal(0, 2, 1000)
    assert drift.column_score(a, a + 1, "wasserstein") == pytest.approx(1 / np.std(a))
    assert drift.column_score(a * 10, a * 10 + 10, "wasserstein") == pytest.approx(drift.column_score(a, a + 1, "wasserstein"))


def test_wasserstein_constant_reference():
    assert drift.column_score(np.ones(10), np.zeros(10), "wasserstein") == 0.0


def test_unknown_method():
    with pytest.raises(ValueError, match="unknown"):
        drift.column_score(np.ones(3), np.ones(3), "psi")


@pytest.mark.parametrize("score, method, threshold, expected", [
    (0.01, "ks", 0.05, True), (0.5, "ks", 0.05, False),
    (0.3, "wasserstein", 0.2, True), (0.2, "wasserstein", 0.2, True), (0.1, "wasserstein", 0.2, False),
])
def test_is_drift(score, method, threshold, expected):
    assert drift.is_drift(score, method, threshold) is expected


def test_drift_report_share_and_detected():
    ref = pd.DataFrame({c: rng.normal(0, 1, 400) for c in "abcd"})
    cur = ref.sample(100, random_state=0).copy()
    cur["a"] += 3
    summary = drift.drift_report(ref, cur, list("abcd"), "ks", 0.05)
    assert summary["drifted"] == ["a"] and summary["share"] == 0.25 and not summary["detected"]
    cur["b"] += 3
    summary = drift.drift_report(ref, cur, list("abcd"), "ks", 0.05)
    assert summary["drifted"] == ["a", "b"] and summary["detected"]
    assert summary["n_reference"] == 400 and summary["n_current"] == 100


def test_drift_report_ignores_nan():
    ref = pd.DataFrame({"a": [*rng.normal(0, 1, 100), np.nan]})
    assert not np.isnan(drift.drift_report(ref, ref, ["a"], "ks", 0.05)["scores"]["a"])


def test_drift_figure_one_axis_per_column():
    ref = pd.DataFrame({"a": rng.normal(0, 1, 50), "b": rng.normal(0, 1, 50)})
    fig = drift.drift_figure(ref, ref, ["a", "b"], drift.drift_report(ref, ref, ["a", "b"], "ks", 0.05))
    assert len(fig.axes) == 2


# windows ----------------------------------------------------------------------
def test_window_is_left_open_right_closed():
    df = pd.DataFrame({"t": pd.date_range("2026-01-01", periods=10, freq="D")})
    out = drift.window(df, "t", pd.Timestamp("2026-01-10"), 3)
    assert out["t"].dt.day.tolist() == [8, 9, 10]


def test_same_months_before():
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", "2026-12-31", freq="D")})
    current = df[df["d"] >= "2026-11-15"]
    ref = drift.same_months_before(df, "d", current)
    assert set(ref["d"].dt.month) == {11, 12}
    assert ref["d"].max() < current["d"].min() - pd.Timedelta(days=60)
    assert set(ref["d"].dt.year) == {2024, 2025}


# performance ------------------------------------------------------------------
def test_performance_values():
    scored = pd.DataFrame({"Y": [10, 20, 0, 40], "Y_pred": [12, 18, 1, 40]})
    perf = drift.performance(scored)
    assert perf["mae"] == pytest.approx(1.25)
    assert perf["rmse"] == pytest.approx(np.sqrt((4 + 4 + 1) / 4))
    assert perf["mape"] == pytest.approx((0.2 + 0.1 + 0) / 3)             # Y = 0 excluded
    assert perf["bias"] == pytest.approx(0.25)


def test_performance_all_zero_and_single_row():
    perf = drift.performance(pd.DataFrame({"Y": [0], "Y_pred": [1]}))
    assert np.isnan(perf["mape"]) and np.isnan(perf["r2"]) and perf["mae"] == 1


# main -------------------------------------------------------------------------
@pytest.fixture
def year_db(tmp_path):
    '''400 days of taxi and weather ending yesterday (the target check needs the same weeks a year earlier).'''
    end = pd.Timestamp.now().normalize() - pd.Timedelta(hours=1)
    taxi_df = make_taxi(end - pd.Timedelta(hours=24 * 400 - 1), 24 * 400)
    return build_db(tmp_path / "year.db", taxi_df, end), taxi_df


def drift_runs() -> pd.DataFrame:
    return mlflow.search_runs(experiment_names=["taxi-drift"])


def test_main_logs_checks(year_db, mlflow_store):
    db, _ = year_db
    assert drift.main(["--db", str(db)]) == 0
    run = drift_runs().iloc[0]
    assert run["metrics.target_drift_detected"] == 0                       # same synthetic process every year
    assert 0 <= run["metrics.target_score_Y"] < drift.TARGET_TEST[1]
    for c in drift.WEATHER_NUM:
        assert f"metrics.weather_score_{c}" in run
    artifacts = {a.path for a in MlflowClient().list_artifacts(run["run_id"], "reports")}
    assert artifacts == {f"reports/drift_{n}.{ext}" for n in ("target", "weather") for ext in ("png", "json")}


def test_main_detects_target_drift(tmp_path, mlflow_store):
    end = pd.Timestamp.now().normalize() - pd.Timedelta(hours=1)
    taxi_df = make_taxi(end - pd.Timedelta(hours=24 * 400 - 1), 24 * 400)
    recent = taxi_df["time"] > end - pd.Timedelta(days=28)
    taxi_df.loc[recent, "Y"] = (taxi_df.loc[recent, "Y"] * 0.5).round().astype(int)       # demand halved
    db = build_db(tmp_path / "drift.db", taxi_df, end)
    drift.main(["--db", str(db)])
    assert drift_runs().iloc[0]["metrics.target_drift_detected"] == 1


def test_main_scores_past_forecast(year_db, mlflow_store):
    db, taxi_df = year_db
    past = taxi_df.tail(48).assign(Y_pred=lambda d: d["Y"] + 2)[["time", "Y_pred"]]
    mlflow.set_experiment("taxi-forecasting")
    with mlflow.start_run() as fc:
        mlflow.log_text(past.to_csv(index=False), "forecast.csv")
    drift.main(["--db", str(db), "--forecast-run", fc.info.run_id])
    run = drift_runs().iloc[0]
    assert run["metrics.realized_hours"] == 48 and run["metrics.realized_mae"] == pytest.approx(2)
    assert run["metrics.realized_bias"] == pytest.approx(2)
    assert MlflowClient().get_run(fc.info.run_id).data.metrics["realized_mae"] == pytest.approx(2)


def test_main_forecast_not_realized_yet(year_db, mlflow_store, capsys):
    db, taxi_df = year_db
    future = pd.DataFrame({"time": pd.date_range(taxi_df["time"].max() + pd.Timedelta(hours=1), periods=5, freq="h"),
                           "Y_pred": 1})
    mlflow.set_experiment("taxi-forecasting")
    with mlflow.start_run() as fc:
        mlflow.log_text(future.to_csv(index=False), "forecast.csv")
    drift.main(["--db", str(db), "--forecast-run", fc.info.run_id])
    assert "no realized hours yet" in capsys.readouterr().out
