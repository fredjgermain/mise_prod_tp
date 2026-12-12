'''domain/weather.py: schemas, wrangle, Open-Meteo calls (mocked), transformer, features, weather_future.'''
import pandas as pd
import portion as P
import pytest

import domain.weather as weather
from common.utils import schema_validations
from conftest import make_weather

D = pd.Timestamp("2026-03-01")
DAY = pd.Timedelta(days=1)
FLAGS = ["fog", "heavy_fog", "thunder", "icy_rain", "haze"]


def open_meteo_daily(start, n: int, codes=None) -> dict:
    '''Open-Meteo "daily" payload, as returned by the API.'''
    days = pd.date_range(start, periods=n, freq="D").strftime("%Y-%m-%d").tolist()
    return {
        "time": days,
        "precipitation_sum": [1.0] * n, "snowfall_sum": [0.0] * n,
        "temperature_2m_max": [10.0] * n, "temperature_2m_min": [2.0] * n,
        "windspeed_10m_mean": [12.0] * n, "weathercode": codes or [0] * n,
    }


# SCHEMAS ----------------------------------------------------------------------
def test_curated_schema_accepts_synthetic():
    assert schema_validations(make_weather(D, D + 9 * DAY), weather.WeatherCuratedSchema).empty


def test_curated_schema_rejects_gap_and_bad_values():
    df = make_weather(D, D + 9 * DAY)
    assert not schema_validations(df.drop(index=3), weather.WeatherCuratedSchema).empty
    bad = df.copy()
    bad.loc[0, "prcp"] = -1
    assert not schema_validations(bad, weather.WeatherCuratedSchema).empty


def test_raw_schema_accepts_gap():
    assert schema_validations(make_weather(D, D + 9 * DAY).drop(index=3), weather.WeatherRawSchema).empty


# WRANGLE ----------------------------------------------------------------------
def test_weather_wrangle_columns_and_flags():
    out = weather.weather_wrangle(pd.DataFrame(open_meteo_daily(D, 6, codes=[0, 45, 48, 95, 56, 51])))
    assert set(out.columns) == {"date", "prcp", "snow", "tmax", "wind", "tmin", *FLAGS}
    assert out["fog"].tolist() == [False, True, True, False, False, False]
    assert out["heavy_fog"].tolist() == [False, False, True, False, False, False]
    assert out["thunder"].tolist() == [False, False, False, True, False, False]
    assert out["icy_rain"].tolist() == [False, False, False, False, True, True]    # glaze and drizzle regrouped
    assert not out["haze"].any()
    assert all(out[f].dtype == bool for f in FLAGS)
    assert schema_validations(out, weather.WeatherRawSchema).empty


# OPEN-METEO (mocked) ----------------------------------------------------------
class _Response:
    def __init__(self, payload=None, status=200, text=None):
        self.payload, self.status_code, self.text = payload, status, text or str(payload)

    def json(self):
        if self.payload is None:
            raise ValueError("not json")
        return self.payload


def test_open_meteo_daily_ok(monkeypatch):
    seen = {}
    monkeypatch.setattr(weather.requests, "get",
                        lambda url, params, timeout: seen.update(params) or _Response({"daily": open_meteo_daily(D, 3)}))
    out = weather.weather_fetch_realized("2026-03-01", "2026-03-03")
    assert len(out) == 3 and seen["start_date"] == "2026-03-01" and seen["end_date"] == "2026-03-03"


@pytest.mark.parametrize("response, match", [
    (_Response({"error": True, "reason": "Daily API request limit exceeded"}, status=429), "429.*limit"),
    (_Response({"something": "else"}), "HTTP 200"),
    (_Response(None, status=500, text="<html>"), "invalid response"),
])
def test_open_meteo_daily_errors(monkeypatch, response, match):
    monkeypatch.setattr(weather.requests, "get", lambda url, params, timeout: response)
    with pytest.raises(RuntimeError, match=match):
        weather.weather_fetch_realized("2026-03-01", "2026-03-03")


def test_weather_fetch_forecast_params(monkeypatch):
    seen = {}
    monkeypatch.setattr(weather.requests, "get",
                        lambda url, params, timeout: seen.update(params, url=url) or _Response({"daily": open_meteo_daily(D, 2)}))
    weather.weather_fetch_forecast(forecast_days=2, past_days=1)
    assert "api.open-meteo.com/v1/forecast" in seen["url"]
    assert seen["forecast_days"] == 2 and seen["past_days"] == 1 and seen["timezone"] == "America/New_York"


def test_weather_fetcher_concatenates_interval_parts(monkeypatch):
    calls = []
    monkeypatch.setattr(weather, "weather_fetch_realized",
                        lambda start, end: calls.append((start, end)) or make_weather(start, end))
    out = weather.weather_fetcher(P.closed(D, D + DAY) | P.closed(D + 5 * DAY, D + 6 * DAY))
    assert calls == [("2026-03-01", "2026-03-02"), ("2026-03-06", "2026-03-07")] and len(out) == 4


# TRANSFORMER / FEATURES -------------------------------------------------------
def test_weather_transformer_fills_gap_and_keeps_bool_flags():
    raw = make_weather(D, D + 5 * DAY).drop(index=2)
    out = weather.weather_transformer(raw, P.closed(D, D + 5 * DAY))
    assert len(out) == 6
    filled = out[out["date"] == D + 2 * DAY].iloc[0]
    assert filled["prcp"] == 0 and filled["fog"] == False                     # noqa: E712
    assert all(out[f].dtype == bool for f in FLAGS)
    assert schema_validations(out, weather.WeatherCuratedSchema).empty


def test_weather_transformer_no_deprecation_and_keeps_real_nan():
    '''Issue 9: no pandas warning (reindex fill_value on bool columns), and only the added days are filled.'''
    import warnings
    raw = make_weather(D, D + 5 * DAY).drop(index=2)
    raw.loc[0, "tmax"] = float("nan")                                       # a real missing value, not a missing day
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = weather.weather_transformer(raw, P.closed(D, D + 5 * DAY))
    assert pd.isna(out.loc[0, "tmax"]) and out.loc[2, "tmax"] == 0


def test_weather_features_flags_to_int():
    out = weather.weather_features(make_weather(D, D + 3 * DAY))
    assert all(out[f].dtype.kind == "i" for f in FLAGS)
    assert out["tmax"].dtype.kind == "f"


# weather_future (fetchers mocked) ---------------------------------------------
@pytest.fixture
def today():
    return pd.Timestamp.today().normalize()


def test_weather_future_empty():
    assert weather.weather_future(P.empty()).empty


def test_weather_future_too_far_raises(today):
    with pytest.raises(ValueError, match="days ahead"):
        weather.weather_future(P.closed(today, today + weather.FORECAST_MAX_DAYS * DAY))


def test_weather_future_archive_then_forecast(monkeypatch, today):
    '''Archive has data up to today-3; the forecast covers today-2 ... end.'''
    start, end = today - 5 * DAY, today + 3 * DAY
    calls = {}

    def archive(start, end):
        calls["archive"] = (start, end)
        df = make_weather(start, end)
        df.loc[df["date"] > today - 3 * DAY, ["tmax", "tmin"]] = None       # recent days not in the archive yet
        return df

    def forecast(forecast_days, past_days=0):
        calls["forecast"] = (forecast_days, past_days)
        return make_weather(today - past_days * DAY, today + (forecast_days - 1) * DAY, seed=1)

    monkeypatch.setattr(weather, "weather_fetch_realized", archive)
    monkeypatch.setattr(weather, "weather_fetch_forecast", forecast)
    out = weather.weather_future(P.closed(start, end))

    assert out["date"].tolist() == list(pd.date_range(start, end, freq="D"))
    assert calls["archive"] == (start.strftime("%Y-%m-%d"), (today - DAY).strftime("%Y-%m-%d"))
    assert calls["forecast"] == (4, 2)                                       # today..today+3, plus 2 past days
    assert out["tmax"].notna().all()


def test_weather_future_archive_down_uses_forecast(monkeypatch, today):
    def archive(start, end):
        raise RuntimeError("HTTP 500")

    monkeypatch.setattr(weather, "weather_fetch_realized", archive)
    monkeypatch.setattr(weather, "weather_fetch_forecast",
                        lambda forecast_days, past_days=0: make_weather(today - past_days * DAY, today + (forecast_days - 1) * DAY))
    out = weather.weather_future(P.closed(today - 2 * DAY, today + DAY))
    assert len(out) == 4


def test_weather_future_only_future_skips_archive(monkeypatch, today):
    def archive(start, end):
        raise AssertionError("archive called")

    monkeypatch.setattr(weather, "weather_fetch_realized", archive)
    monkeypatch.setattr(weather, "weather_fetch_forecast",
                        lambda forecast_days, past_days=0: make_weather(today, today + (forecast_days - 1) * DAY))
    out = weather.weather_future(P.closed(today + DAY, today + 2 * DAY))
    assert out["date"].tolist() == [today + DAY, today + 2 * DAY]
