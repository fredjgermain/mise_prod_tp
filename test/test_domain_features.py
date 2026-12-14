'''domain/feature_engineering.py and domain/sources.py.'''
import numpy as np
import pandas as pd
import portion as P
import pytest

import domain.holiday as holiday
import domain.taxi as taxi
import domain.weather as weather
from conftest import make_holiday, make_taxi, make_weather
from domain.feature_engineering import (HISTORY_HOURS, LAG_COLS, calendar_columns, calendar_features, exog_features,
                                        features_engineering, lags_compute, lags_from_end)
from domain.sources import HOLIDAY_SOURCE, TAXI_SOURCE, WEATHER_SOURCE

T0 = pd.Timestamp("2026-01-01")
H = pd.Timedelta(hours=1)


# calendar_features ------------------------------------------------------------
def test_calendar_features_fixed_dummies():
    out = calendar_features(pd.DataFrame({"time": pd.date_range(T0, periods=3, freq="h")}))
    assert {f"month_{m}" for m in range(2, 13)} <= set(out.columns)          # every month, even absent ones
    assert {f"hour_{h}" for h in range(1, 24)} <= set(out.columns)
    assert {f"dayofweek_{d}" for d in range(1, 7)} <= set(out.columns)
    assert "month_1" not in out.columns                                      # drop_first


def test_calendar_features_values():
    t = pd.Timestamp("2026-01-03 08:00")                                     # Saturday, morning rush
    row = calendar_features(pd.DataFrame({"time": [t]})).iloc[0]
    assert row["date"] == t.normalize()
    assert row["is_weekend"] == 1 and row["is_rush_morning"] == 1 and row["is_rush_evening"] == 0
    assert row["hour_8"] == 1 and row["dayofweek_5"] == 1
    assert row["hour_sin"] == pytest.approx(np.sin(2 * np.pi * 8 / 24))


# lags -------------------------------------------------------------------------
def test_lags_compute_columns_and_values():
    df = lags_compute(make_taxi(T0, HISTORY_HOURS + 10))
    assert set(LAG_COLS) <= set(df.columns)
    i = HISTORY_HOURS + 5
    assert df["lag_1"].iloc[i] == df["Y"].iloc[i - 1]
    assert df["lag_168"].iloc[i] == df["Y"].iloc[i - 168]
    assert df["rolling_7d_mean"].iloc[i] == pytest.approx(df["Y"].iloc[i - 168:i].mean())
    assert df["lag_168_diff"].iloc[i] == df["Y"].iloc[i - 168] - df["Y"].iloc[i - 1]


def test_lags_compute_is_idempotent():
    df = lags_compute(make_taxi(T0, 400))
    pd.testing.assert_frame_equal(lags_compute(df), df)


def test_lags_from_end_matches_lags_compute():
    '''The forecast lags (numpy, one row) equal the training lags (pandas) for the next hour.'''
    taxi_df = make_taxi(T0, HISTORY_HOURS + 50)
    lagged = lags_compute(taxi_df)
    for i in (HISTORY_HOURS, HISTORY_HOURS + 20, len(taxi_df) - 1):
        expected = lagged[LAG_COLS].iloc[i].to_numpy(float)
        got = lags_from_end(taxi_df["Y"].to_numpy(float)[:i])
        assert got.shape == (1, len(LAG_COLS))
        np.testing.assert_allclose(got[0], expected, rtol=1e-6, atol=1e-6)


def test_lags_from_end_needs_history():
    with pytest.raises(ValueError, match="need at least"):
        lags_from_end(np.ones(HISTORY_HOURS - 1))


# exog / full features ---------------------------------------------------------
def exog_inputs(start, end):
    return make_weather(start, end), make_holiday(start, end)


def test_exog_features_one_row_per_hour_without_date():
    interval = P.closed(T0, T0 + 47 * H)
    dfw, dfh = exog_inputs(T0, T0 + pd.Timedelta(days=1))
    out = exog_features(interval, dfw, dfh)
    assert out["time"].tolist() == list(pd.date_range(T0, periods=48, freq="h"))
    assert "date" not in out.columns and "holiday_new_year_s_day" in out.columns and "tmax" in out.columns
    assert out.loc[out["time"] < T0 + pd.Timedelta(days=1), "holiday_new_year_s_day"].eq(1).all()
    assert out.drop(columns="time").dtypes.map(lambda d: d.kind in "iuf").all()   # all numeric


def test_exog_features_drops_hours_without_weather():
    interval = P.closed(T0, T0 + 47 * H)
    dfw, dfh = exog_inputs(T0, T0)                                          # only the first day
    assert len(exog_features(interval, dfw, dfh)) == 24


def test_calendar_columns_are_the_calendar_features():
    probe = calendar_features(pd.DataFrame({"time": [T0]}))
    columns = calendar_columns()
    assert columns == [c for c in probe.columns if c not in ("time", "date")]
    assert "hour_sin" in columns and "month_12" in columns and "dayofweek_6" in columns
    dfw, dfh = exog_inputs(T0, T0 + 23 * H)
    exog = exog_features(P.closed(T0, T0 + 23 * H), dfw, dfh).drop(columns=["time"])
    assert set(columns) < set(exog.columns)                                 # weather and holiday columns are the rest
    assert not set(columns) & set(LAG_COLS)


def test_features_engineering_order_lags_then_exog():
    taxi_df = make_taxi(T0, 24 * 20)
    interval = P.closed(taxi_df["time"].min(), taxi_df["time"].max())
    dfw, dfh = exog_inputs(T0, taxi_df["time"].max())
    featured, features = features_engineering(interval, taxi_df, dfw, dfh)
    assert features[:len(LAG_COLS)] == LAG_COLS
    assert list(featured.columns) == ["time", "Y", *features]
    assert len(featured) == len(taxi_df)
    assert featured[LAG_COLS].iloc[HISTORY_HOURS:].notna().all().all()      # complete after the history


# sources ----------------------------------------------------------------------
@pytest.mark.parametrize("source, module, prefix", [
    (TAXI_SOURCE, taxi, "taxi"), (WEATHER_SOURCE, weather, "weather"), (HOLIDAY_SOURCE, holiday, "holiday"),
])
def test_sources_wiring(source, module, prefix):
    assert source.raw_table == module.RAW_TABLE and source.curated_table == module.CURATED_TABLE
    assert source.time_field == module.TIME_FIELD and source.time_delta == module.TIME_DELTA
    assert source.fetcher is getattr(module, f"{prefix}_fetcher")
    assert source.transformer is getattr(module, f"{prefix}_transformer")
    assert source.future_fetcher is getattr(module, f"{prefix}_future")
    assert source.time_field in source.curated_schema.to_schema().columns
