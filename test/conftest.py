'''
Shared fixtures. Run from tp/:  python -m pytest test

Everything is offline: network calls are mocked in the tests that need them,
and every database is a temporary SQLite file (tmp_path), never data/local.db.
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import portion as P
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import common.domain.holiday as holiday          # noqa: E402  (after the sys.path insert)
import common.domain.taxi as taxi                # noqa: E402
import common.domain.weather as weather          # noqa: E402
from common.infra.local_repository import LocalRepository   # noqa: E402
from etl.pipeline import to_records               # noqa: E402


# SYNTHETIC DATA ---------------------------------------------------------------
def make_taxi(start, periods: int, seed: int = 0) -> pd.DataFrame:
    '''Curated-like taxi series: one row per hour, daily seasonality + noise, Y >= 0 (int).'''
    rng = np.random.default_rng(seed)
    dates = pd.date_range(pd.Timestamp(start), periods=periods, freq="h")
    hour = dates.hour.to_numpy()
    y = 50 + 30 * np.sin(2 * np.pi * (hour - 6) / 24) + rng.normal(0, 5, periods)
    return pd.DataFrame({"date": dates, "Y": np.clip(np.round(y), 0, None).astype(int)})


def make_weather(start, end, seed: int = 0) -> pd.DataFrame:
    '''Curated-like weather: one row per day, WeatherCuratedSchema columns and dtypes.'''
    rng = np.random.default_rng(seed)
    dates = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    n = len(dates)
    tmax = rng.normal(15, 8, n)
    return pd.DataFrame({
        "date": dates,
        "prcp": rng.exponential(2, n).round(1),
        "snow": np.zeros(n),
        "tmax": tmax.round(1),
        "wind": rng.uniform(5, 25, n).round(1),
        "tmin": (tmax - rng.uniform(3, 10, n)).round(1),
        "fog": rng.random(n) < 0.1,
        "heavy_fog": np.zeros(n, dtype=bool),
        "thunder": rng.random(n) < 0.05,
        "icy_rain": np.zeros(n, dtype=bool),
        "haze": np.zeros(n, dtype=bool),
    })


def make_holiday(start, end) -> pd.DataFrame:
    '''Curated-like holidays: one row per day, holiday name or "" (uses the real holidays package, offline).'''
    interval = P.closed(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    return holiday.holiday_transformer(holiday.holiday_fetcher(interval), interval)


def store(repo: LocalRepository, table: str, schema, df: pd.DataFrame, pk: str = "date") -> None:
    repo.create_table(table, schema, [pk])
    repo.upsert(table, to_records(df))


# FIXTURES ---------------------------------------------------------------------
@pytest.fixture
def repo(tmp_path) -> LocalRepository:
    return LocalRepository(str(tmp_path / "test.db"))


@pytest.fixture
def curated_repo(repo):
    '''
    Temporary repository with curated taxi (60 days), weather and holidays covering the same days.
    Returns (repo, taxi_df).
    '''
    taxi_df = make_taxi("2026-01-01", 24 * 60)
    days = (taxi_df["date"].min(), taxi_df["date"].max())
    store(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi_df)
    store(repo, weather.CURATED_TABLE, weather.WeatherCuratedSchema, make_weather(*days))
    store(repo, holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, make_holiday(*days))
    return repo, taxi_df
