'''common/domain/weather.py: schemas, Open-Meteo fetchers (mocked), wrangling, transformer, features, future.'''
import numpy as np
import pandas as pd
import portion as P
import pytest

import common.domain.weather as weather
from common.utils import schema_validations
from conftest import make_weather

DAY = pd.Timedelta(days=1)


def _daily(start, periods: int, codes=None) -> dict:
    '''Open-Meteo "daily" payload.'''
    days = pd.date_range(pd.Timestamp(start), periods=periods, freq="D")
    return {
        "time": [d.strftime("%Y-%m-%d") for d in days],
        "precipitation_sum": [1.0] * periods,
        "snowfall_sum": [0.0] * periods,
        "temperature_2m_max": [20.0] * periods,
        "windspeed_10m_mean": [10.0] * periods,
        "temperature_2m_min": [10.0] * periods,
        "weathercode": codes if codes is not None else [0] * periods,
    }


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


@pytest.fixture
def fake_get(monkeypatch):
    '''Replaces requests.get; records (url, params) and answers with the requested days.'''
    calls = []

    def get(url, params):
        calls.append((url, params))
        if "archive" in url:
            start, end = pd.Timestamp(params["start_date"]), pd.Timestamp(params["end_date"])
            return _Response({"daily": _daily(start, (end - start).days + 1)})
        today = pd.Timestamp.today().normalize()
        start = today - params["past_days"] * DAY
        return _Response({"daily": _daily(start, params["past_days"] + params["forecast_days"])})

    monkeypatch.setattr(weather.requests, "get", get)
    return calls


# SCHEMAS ----------------------------------------------------------------------
def test_curated_schema_accepts_synthetic_weather():
    assert schema_validations(make_weather("2026-01-01", "2026-01-31"), weather.WeatherCuratedSchema).empty


def test_curated_schema_rejects_gap():
    df = make_weather("2026-01-01", "2026-01-10").drop(index=4).reset_index(drop=True)
    assert not schema_validations(df, weather.WeatherCuratedSchema).empty


@pytest.mark.parametrize("column, value", [("tmax", 250.0), ("tmin", -150.0), ("prcp", -1.0)])
def test_curated_schema_rejects_out_of_range(column, value):
    df = make_weather("2026-01-01", "2026-01-05")
    df.loc[2, column] = value
    assert not schema_validations(df, weather.WeatherCuratedSchema).empty


def test_curated_schema_rejects_non_bool_flags():
    df = make_weather("2026-01-01", "2026-01-05")
    df["fog"] = df["fog"].astype(int)
    assert not schema_validations(df, weather.WeatherCuratedSchema).empty


# WRANGLING --------------------------------------------------------------------
def test_wrangle_renames_and_types():
    df = weather.weather_wrangle(pd.DataFrame(_daily("2026-01-01", 3)))
    assert set(df.columns) == {"date", "prcp", "snow", "tmax", "wind", "tmin",
                               "fog", "heavy_fog", "thunder", "icy_rain", "haze"}
    assert df["date"].tolist() == list(pd.date_range("2026-01-01", periods=3, freq="D"))
    for flag in ("fog", "heavy_fog", "thunder", "icy_rain", "haze"):
        assert df[flag].dtype == bool
    assert schema_validations(df, weather.WeatherRawSchema).empty


@pytest.mark.parametrize("code, expected", [
    (0, set()),
    (45, {"fog"}),
    (48, {"fog", "heavy_fog"}),
    (95, {"thunder"}),
    (96, {"thunder", "icy_rain"}),       # hail is grouped into icy_rain
    (53, {"icy_rain"}),
    (57, {"icy_rain"}),                  # freezing drizzle (glaze) too
])
def test_wrangle_weathercode_flags(code, expected):
    row = weather.weather_wrangle(pd.DataFrame(_daily("2026-01-01", 1, codes=[code]))).iloc[0]
    flags = {f for f in ("fog", "heavy_fog", "thunder", "icy_rain", "haze") if row[f]}
    assert flags == expected


# FETCHERS (mocked) ------------------------------------------------------------
def test_fetch_realized_queries_archive(fake_get):
    df = weather.weather_fetch_realized(start="2026-01-01", end="2026-01-05")
    url, params = fake_get[0]
    assert "archive-api.open-meteo.com" in url
    assert params["start_date"] == "2026-01-01" and params["end_date"] == "2026-01-05"
    assert params["latitude"] == weather.COORDS["latitude"]
    assert len(df) == 5


def test_fetch_forecast_uses_local_timezone(fake_get):
    weather.weather_fetch_forecast(forecast_days=3, past_days=1)
    url, params = fake_get[0]
    assert "api.open-meteo.com/v1/forecast" in url
    assert params["timezone"] == "America/New_York"
    assert (params["forecast_days"], params["past_days"]) == (3, 1)


def test_fetcher_one_call_per_atomic_interval(fake_get):
    interval = (P.closed(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-03"))
                | P.closed(pd.Timestamp("2026-01-10"), pd.Timestamp("2026-01-11")))
    df = weather.weather_fetcher(interval)
    assert len(fake_get) == 2
    assert len(df) == 5


# TRANSFORMER / FEATURES -------------------------------------------------------
def test_transformer_fills_missing_days_and_keeps_dtypes():
    df = make_weather("2026-01-01", "2026-01-05").drop(index=2).reset_index(drop=True)
    trf = weather.weather_transformer(df, P.empty())
    assert len(trf) == 5
    assert trf.loc[2, "prcp"] == 0 and not trf.loc[2, "fog"]
    assert trf["fog"].dtype == bool                         # regression: 0 used to turn flags into object
    assert schema_validations(trf, weather.WeatherCuratedSchema).empty


def test_features_bool_to_int():
    df = weather.weather_features(make_weather("2026-01-01", "2026-01-05"))
    for flag in ("fog", "heavy_fog", "thunder", "icy_rain", "haze"):
        assert df[flag].dtype.kind == "i"
    assert df["tmax"].dtype == float


# FUTURE -----------------------------------------------------------------------
def test_future_empty_interval():
    assert weather.weather_future(P.empty()).empty


def test_future_refuses_beyond_forecast_limit():
    today = pd.Timestamp.today().normalize()
    with pytest.raises(ValueError):
        weather.weather_future(P.closed(today, today + weather.FORECAST_MAX_DAYS * DAY))


def test_future_combines_archive_and_forecast(monkeypatch):
    today = pd.Timestamp.today().normalize()
    calls = {}

    def realized(start, end):                   # the archive lags: yesterday comes back empty (NaN)
        calls["realized"] = (start, end)
        df = make_weather(start, end)
        df.loc[df.index[-1], "tmax"] = np.nan
        return df

    def forecast(forecast_days, past_days):
        calls["forecast"] = (forecast_days, past_days)
        return make_weather(today - past_days * DAY, today + (forecast_days - 1) * DAY, seed=1)

    monkeypatch.setattr(weather, "weather_fetch_realized", realized)
    monkeypatch.setattr(weather, "weather_fetch_forecast", forecast)

    interval = P.closed(today - 3 * DAY, today + 2 * DAY)
    df = weather.weather_future(interval)

    assert calls["realized"] == ((today - 3 * DAY).strftime("%Y-%m-%d"), (today - DAY).strftime("%Y-%m-%d"))
    assert calls["forecast"] == (3, 1)          # today..today+2, plus yesterday missing from the archive
    assert df["date"].tolist() == list(pd.date_range(today - 3 * DAY, today + 2 * DAY, freq="D"))
    assert schema_validations(df, weather.WeatherCuratedSchema).empty


def test_future_only_forecast_when_interval_starts_today(monkeypatch):
    today = pd.Timestamp.today().normalize()
    monkeypatch.setattr(weather, "weather_fetch_realized", lambda **kw: pytest.fail("archive should not be called"))
    monkeypatch.setattr(weather, "weather_fetch_forecast",
                        lambda forecast_days, past_days: make_weather(today, today + (forecast_days - 1) * DAY))
    df = weather.weather_future(P.closed(today, today + 2 * DAY))
    assert len(df) == 3
