'''common/domain/taxi.py: schemas, fetchers (mocked), transformer, features, placeholders.'''
import numpy as np
import pandas as pd
import portion as P
import pytest
import requests

import common.domain.taxi as taxi
from common.utils import schema_validations
from conftest import make_taxi


# SCHEMAS ----------------------------------------------------------------------
def test_curated_schema_accepts_continuous_series():
    assert schema_validations(make_taxi("2026-01-01", 48), taxi.TaxiCuratedSchema).empty


def test_curated_schema_rejects_gap():
    df = make_taxi("2026-01-01", 48).drop(index=10).reset_index(drop=True)
    assert not schema_validations(df, taxi.TaxiCuratedSchema).empty


def test_curated_schema_rejects_negative_y():
    df = make_taxi("2026-01-01", 5)
    df.loc[2, "Y"] = -1
    assert not schema_validations(df, taxi.TaxiCuratedSchema).empty


def test_raw_schema_accepts_gaps_but_not_unsorted():
    df = make_taxi("2026-01-01", 10).drop(index=[3, 4]).reset_index(drop=True)
    assert schema_validations(df, taxi.TaxiRawSchema).empty
    assert not schema_validations(df.iloc[::-1].reset_index(drop=True), taxi.TaxiRawSchema).empty


# FETCHERS (mocked) ------------------------------------------------------------
def _trips(times) -> pd.DataFrame:
    '''TLC-like parquet content: one row per trip.'''
    return pd.DataFrame({"lpep_pickup_datetime": pd.to_datetime(times), "VendorID": 1})


def test_taxi_wrangle_counts_trips_per_hour_and_drops_other_months():
    trips = _trips(["2026-03-01 00:10", "2026-03-01 00:50", "2026-03-01 02:05",
                    "2026-02-28 23:59",                      # previous month: dropped
                    "2026-04-01 00:00"])                     # next month: dropped
    df = taxi.taxi_wrangle(trips, 2026, 3)
    assert list(df.columns) == ["date", "Y"]
    assert df["date"].tolist() == [pd.Timestamp("2026-03-01 00:00"), pd.Timestamp("2026-03-01 02:00")]
    assert df["Y"].tolist() == [2, 1]                        # hours without trips are absent (filled later)


def test_fetch_taxi_data_retries_then_raises(monkeypatch):
    calls = []

    def failing_get(url, timeout):
        calls.append(url)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(taxi.requests, "get", failing_get)
    monkeypatch.setattr(taxi.time, "sleep", lambda s: None)
    with pytest.raises(Exception, match="reties exhausted"):
        taxi.fetch_taxi_data("http://x/", "green_tripdata", 2026, 3, retries=2)
    assert len(calls) == 2
    assert calls[0] == "http://x/green_tripdata_2026-03.parquet"


def test_taxi_fetch_realized_stops_at_first_missing_month(monkeypatch):
    def fake_fetch(base_url, prefix, year, month):
        if month == 3:
            raise Exception("not published")
        return _trips([f"{year}-{month:02d}-01 05:00"])

    monkeypatch.setattr(taxi, "fetch_taxi_data", fake_fetch)
    df = taxi.taxi_fetch_realized("green_tripdata", start="2026-01-01", end="2026-04-30")
    assert sorted(df["date"].dt.month.unique()) == [1, 2]    # stops at March, April never fetched


def test_taxi_fetch_realized_nothing_published(monkeypatch):
    monkeypatch.setattr(taxi, "fetch_taxi_data", lambda *a: (_ for _ in ()).throw(Exception("404")))
    assert taxi.taxi_fetch_realized("green_tripdata", start="2026-01-01", end="2026-01-31").empty


def test_taxi_fetcher_filters_to_interval(monkeypatch):
    def fake_realized(prefix, start, end):
        return pd.DataFrame({"date": pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h"), "Y": 1})

    monkeypatch.setattr(taxi, "taxi_fetch_realized", fake_realized)
    interval = P.openclosed(pd.Timestamp("2026-01-01 10:00"), pd.Timestamp("2026-01-01 12:00"))
    df = taxi.taxi_fetcher(interval)
    assert df["date"].tolist() == [pd.Timestamp("2026-01-01 11:00"), pd.Timestamp("2026-01-01 12:00")]


def test_taxi_fetcher_empty_returns_typed_frame(monkeypatch):
    monkeypatch.setattr(taxi, "taxi_fetch_realized", lambda prefix, start, end: pd.DataFrame())
    df = taxi.taxi_fetcher(P.closed(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")))
    assert df.empty
    assert list(df.columns) == ["date", "Y"]


# TRANSFORMER ------------------------------------------------------------------
def test_taxi_transformer_fills_missing_hours_with_zero():
    raw = make_taxi("2026-01-01", 6).drop(index=[2, 3]).reset_index(drop=True)
    trf = taxi.taxi_transformer(raw, P.empty())
    assert len(trf) == 6
    assert trf.loc[2:3, "Y"].tolist() == [0, 0]
    assert schema_validations(trf, taxi.TaxiCuratedSchema).empty


def test_taxi_transformer_sorts():
    raw = make_taxi("2026-01-01", 5).iloc[::-1]
    assert taxi.taxi_transformer(raw, P.empty())["date"].is_monotonic_increasing


# FEATURES ---------------------------------------------------------------------
def test_lag_constants():
    assert taxi.HISTORY_HOURS == 336
    assert len(taxi.LAG_COLS) == len(set(taxi.LAG_COLS)) == len(taxi.SHORT_LAGS) + 2 * len(taxi.ROLLING_DAYS) + 2


def test_calendar_features_columns():
    df = taxi.calendar_features(make_taxi("2026-01-03 05:00", 3))     # a Saturday
    assert df["time"].tolist() == list(pd.date_range("2026-01-03 05:00", periods=3, freq="h"))
    assert (df["date"] == pd.Timestamp("2026-01-03")).all()          # normalized: daily merge key
    assert df["is_weekend"].tolist() == [1, 1, 1]
    assert df["is_rush_morning"].tolist() == [0, 0, 1]               # 05h, 06h, 07h


def test_calendar_features_dummies_are_fixed():
    '''A 3-hour frame still gets every month_*, hour_* and dayofweek_* column.'''
    cols = taxi.calendar_features(make_taxi("2026-06-01", 3)).columns
    def dummies(prefix):
        return [c for c in cols if c.startswith(prefix) and c.removeprefix(prefix).isdigit()]

    assert dummies("month_") == [f"month_{m}" for m in range(2, 13)]           # drop_first: month_1 is the reference
    assert dummies("hour_") == [f"hour_{h}" for h in range(1, 24)]
    assert dummies("dayofweek_") == [f"dayofweek_{d}" for d in range(1, 7)]


def test_calendar_features_refuses_its_own_output():
    once = taxi.calendar_features(make_taxi("2026-01-01", 3))
    with pytest.raises(ValueError):
        taxi.calendar_features(once)


def test_lags_compute_values():
    df = taxi.lags_compute(make_taxi("2026-01-01", 400))
    y = df["Y"].astype(float)
    assert df.loc[200, "lag_1"] == y[199]
    assert df.loc[200, "lag_168"] == y[32]
    assert df.loc[200, "lag_168_diff"] == y[32] - y[199]
    assert df.loc[200, "rolling_7d_mean"] == pytest.approx(y[200 - 168:200].mean())
    assert df.loc[:335, "rolling_14d_mean"].isna().all()
    assert not np.isnan(df.loc[336, "rolling_14d_mean"])


def test_lags_compute_is_idempotent():
    once = taxi.lags_compute(make_taxi("2026-01-01", 400))
    pd.testing.assert_frame_equal(taxi.lags_compute(once), once)


def test_lags_compute_does_not_modify_input():
    df = make_taxi("2026-01-01", 400)
    taxi.lags_compute(df)
    assert list(df.columns) == ["date", "Y"]


def test_lags_at_matches_lags_compute():
    '''lags_at (forecasting) and lags_compute (training) must give the same features.'''
    curated = make_taxi("2026-01-01", 24 * 30)
    full = taxi.lags_compute(curated)
    y = curated["Y"].to_numpy(dtype=float)
    for i in [taxi.HISTORY_HOURS, 500, len(curated) - 1]:
        np.testing.assert_allclose(taxi.lags_at(y, i), full.loc[i, taxi.LAG_COLS].to_numpy(dtype=float), rtol=1e-9)


def test_lags_at_needs_history():
    with pytest.raises(ValueError):
        taxi.lags_at(np.zeros(400), taxi.HISTORY_HOURS - 1)


def test_taxi_features_drops_incomplete_rows():
    curated = make_taxi("2026-01-01", 400)
    df = taxi.taxi_features(curated)
    assert len(df) == 400 - taxi.HISTORY_HOURS
    assert df["time"].iloc[0] == curated["date"].iloc[taxi.HISTORY_HOURS]
    assert not df.drop(columns=["Y"]).isna().any().any()
    assert df.columns[0] == "Y"
    assert set(taxi.LAG_COLS) <= set(df.columns)


def test_taxi_features_too_short_is_empty():
    assert taxi.taxi_features(make_taxi("2026-01-01", taxi.HISTORY_HOURS)).empty


# FORECASTING ------------------------------------------------------------------
def test_taxi_future_respects_open_bounds():
    interval = P.openclosed(pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-01-01 03:00"))
    df = taxi.taxi_future(interval)
    assert df["date"].tolist() == list(pd.date_range("2026-01-01 01:00", periods=3, freq="h"))
    assert (df["Y"] == 0).all()


def test_taxi_future_closed_interval_includes_both_ends():
    df = taxi.taxi_future(P.closed(pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-01-01 03:00")))
    assert len(df) == 4


def test_taxi_future_follows_curated_schema():
    history = make_taxi("2026-01-01", 5)
    future = taxi.taxi_future(P.openclosed(history["date"].max(), history["date"].max() + pd.Timedelta(hours=3)))
    assert schema_validations(pd.concat([history, future], ignore_index=True), taxi.TaxiCuratedSchema).empty


def test_taxi_future_empty_interval():
    df = taxi.taxi_future(P.empty())
    assert df.empty
    assert list(df.columns) == ["date", "Y"]
