'''domain/taxi.py: schemas, wrangle, transformer, future placeholders, fetchers (network mocked).'''
import io

import numpy as np
import pandas as pd
import portion as P
import pytest

import domain.taxi as taxi
from common.utils import schema_validations
from conftest import make_taxi

T0 = pd.Timestamp("2026-03-01")
H = pd.Timedelta(hours=1)


# SCHEMAS ----------------------------------------------------------------------
def test_curated_schema_accepts_continuous_hours():
    assert schema_validations(make_taxi(T0, 48), taxi.TaxiCuratedSchema).empty


def test_curated_schema_rejects_gap():
    assert not schema_validations(make_taxi(T0, 48).drop(index=5), taxi.TaxiCuratedSchema).empty


def test_raw_schema_accepts_gap_but_not_negative_or_unsorted():
    df = make_taxi(T0, 48).drop(index=5)
    assert schema_validations(df, taxi.TaxiRawSchema).empty
    neg = df.copy()
    neg.loc[neg.index[0], "Y"] = -1
    assert not schema_validations(neg, taxi.TaxiRawSchema).empty
    assert not schema_validations(df.iloc[::-1], taxi.TaxiRawSchema).empty


def test_schemas_reject_duplicate_hours():
    df = make_taxi(T0, 5)
    assert not schema_validations(pd.concat([df, df.tail(1)]), taxi.TaxiRawSchema).empty


# WRANGLE ----------------------------------------------------------------------
def test_taxi_wrangle_counts_trips_per_hour_and_drops_other_months():
    trips = pd.DataFrame({"lpep_pickup_datetime": pd.to_datetime([
        "2026-03-01 00:05", "2026-03-01 00:50", "2026-03-01 02:10",
        "2026-02-28 23:59",                                     # previous month: dropped
        "2026-04-01 00:00",                                     # next month: dropped
    ]), "Fare Amount": 1.0})
    out = taxi.taxi_wrangle(trips, 2026, 3)
    assert list(out.columns) == ["time", "Y"]
    assert out["time"].tolist() == [T0, T0 + 2 * H]
    assert out["Y"].tolist() == [2, 1]


# TRANSFORMER ------------------------------------------------------------------
def test_taxi_transformer_fills_missing_hours_with_zero():
    raw = make_taxi(T0, 10).drop(index=[3, 4]).sample(frac=1, random_state=0)
    out = taxi.taxi_transformer(raw, P.closed(T0, T0 + 9 * H))
    assert len(out) == 10 and out["time"].is_monotonic_increasing
    assert out.loc[out["time"] == T0 + 3 * H, "Y"].item() == 0
    assert schema_validations(out, taxi.TaxiCuratedSchema).empty


def test_taxi_transformer_parses_string_times():
    raw = make_taxi(T0, 3).astype({"time": str})
    assert pd.api.types.is_datetime64_any_dtype(taxi.taxi_transformer(raw, P.empty())["time"])


# FUTURE -----------------------------------------------------------------------
def test_taxi_future_one_row_per_hour_at_default():
    out = taxi.taxi_future(P.closed(T0, T0 + 5 * H))
    assert out["time"].tolist() == list(pd.date_range(T0, periods=6, freq="h"))
    assert (out["Y"] == 0).all() and out["Y"].dtype == np.int64
    assert schema_validations(out, taxi.TaxiCuratedSchema).empty


def test_taxi_future_open_bounds_and_minutes():
    out = taxi.taxi_future(P.open(T0 + pd.Timedelta(minutes=30), T0 + 3 * H))
    assert out["time"].tolist() == [T0 + H, T0 + 2 * H]


def test_taxi_future_empty():
    out = taxi.taxi_future(P.empty())
    assert out.empty and list(out.columns) == ["time", "Y"]


# FETCHERS (network mocked) ----------------------------------------------------
def test_taxi_fetcher_filters_to_interval(monkeypatch):
    month = make_taxi("2026-03-01", 24 * 31)
    monkeypatch.setattr(taxi, "taxi_fetch_realized", lambda prefix, start, end: month)
    out = taxi.taxi_fetcher(P.closed(T0 + 5 * H, T0 + 10 * H))
    assert out["time"].tolist() == list(pd.date_range(T0 + 5 * H, periods=6, freq="h"))


def test_taxi_fetcher_nothing_published(monkeypatch):
    monkeypatch.setattr(taxi, "taxi_fetch_realized", lambda prefix, start, end: pd.DataFrame())
    out = taxi.taxi_fetcher(P.closed(T0, T0 + H))
    assert out.empty and list(out.columns) == ["time", "Y"]


def test_taxi_fetcher_one_call_per_interval_part(monkeypatch):
    calls = []

    def fake(prefix, start, end):
        calls.append((start, end))
        return make_taxi(start, 24)

    monkeypatch.setattr(taxi, "taxi_fetch_realized", fake)
    interval = P.closed(T0, T0 + 23 * H) | P.closed(T0 + pd.Timedelta(days=5), T0 + pd.Timedelta(days=5, hours=23))
    out = taxi.taxi_fetcher(interval)
    assert calls == [("2026-03-01", "2026-03-01"), ("2026-03-06", "2026-03-06")]
    assert len(out) == 48


class _Response:
    def __init__(self, content=b"", status=200):
        self.content, self.status_code = content, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _parquet(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


def test_fetch_taxi_data_reads_parquet(monkeypatch):
    trips = pd.DataFrame({"lpep_pickup_datetime": pd.to_datetime(["2026-03-01 00:05"])})
    urls = []
    monkeypatch.setattr(taxi.requests, "get", lambda url, timeout: urls.append(url) or _Response(_parquet(trips)))
    monkeypatch.setattr(taxi.time, "sleep", lambda s: None)
    out = taxi.fetch_taxi_data("http://x/", "green_tripdata", 2026, 3)
    assert urls == ["http://x/green_tripdata_2026-03.parquet"] and len(out) == 1


def test_fetch_taxi_data_retries_then_fails(monkeypatch):
    calls = []
    monkeypatch.setattr(taxi.requests, "get", lambda url, timeout: calls.append(url) or _Response(status=404))
    monkeypatch.setattr(taxi.time, "sleep", lambda s: None)
    with pytest.raises(Exception, match="retries exhausted|reties exhausted"):
        taxi.fetch_taxi_data("http://x/", "green_tripdata", 2026, 3)
    assert len(calls) == 2


def test_taxi_fetch_realized_stops_at_first_unpublished_month(monkeypatch):
    def fake_fetch(base_url, prefix, year, month, retries=2):
        if month == 3:
            raise Exception("not published")
        return pd.DataFrame({"lpep_pickup_datetime": [pd.Timestamp(year, month, 1, 1)]})

    monkeypatch.setattr(taxi, "fetch_taxi_data", fake_fetch)
    out = taxi.taxi_fetch_realized("green_tripdata", "2026-01-01", "2026-04-30")
    assert sorted(out["time"].dt.month.tolist()) == [1, 2]
