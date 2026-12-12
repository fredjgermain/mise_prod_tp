'''
Shared fixtures. Run from tp/:  python -m pytest

Everything is offline: requests.get is blocked (tests that need it mock it), every database is a
temporary SQLite file and every MLflow store is temporary. data/local.db and data/mlflow.db are never touched.
'''
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import portion as P
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import domain.holiday as holiday                    # noqa: E402  (after the sys.path insert)
import domain.taxi as taxi                          # noqa: E402
import domain.weather as weather                    # noqa: E402
from etl.pipeline import to_records                 # noqa: E402
from infra.local_repository import LocalRepository  # noqa: E402


# SYNTHETIC DATA ---------------------------------------------------------------
def make_taxi(start, periods: int, seed: int = 0) -> pd.DataFrame:
    '''Curated-like taxi: one row per hour ("time", Y int >= 0), daily + weekly seasonality + noise.'''
    rng = np.random.default_rng(seed)
    times = pd.date_range(pd.Timestamp(start), periods=periods, freq="h")
    hour, dow = times.hour.to_numpy(), times.day_of_week.to_numpy()
    y = 60 + 30 * np.sin(2 * np.pi * (hour - 6) / 24) - 10 * (dow >= 5) + rng.normal(0, 4, periods)
    return pd.DataFrame({"time": times, "Y": np.clip(np.round(y), 0, None).astype(int)})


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
        "wind": rng.uniform(5, 25, n).round(1),
        "tmax": tmax.round(1),
        "tmin": (tmax - rng.uniform(3, 10, n)).round(1),
        "fog": rng.random(n) < 0.1,
        "heavy_fog": np.zeros(n, dtype=bool),
        "thunder": rng.random(n) < 0.05,
        "icy_rain": np.zeros(n, dtype=bool),
        "haze": np.zeros(n, dtype=bool),
    })


def make_holiday(start, end) -> pd.DataFrame:
    '''Curated-like holidays: one row per day, name or "" (the holidays package works offline).'''
    interval = P.closed(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    return holiday.holiday_transformer(holiday.holiday_fetcher(interval), interval)


def store(repo: LocalRepository, table: str, schema, df: pd.DataFrame, pk: str) -> None:
    repo.create_table(table, schema, [pk])
    repo.upsert(table, to_records(df))


def build_db(path: Path, taxi_df: pd.DataFrame, exog_end) -> Path:
    '''SQLite file with curated taxi, plus weather and holidays from the first taxi day to exog_end.'''
    repo = LocalRepository(str(path))
    first = taxi_df["time"].min()
    store(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi_df, "time")
    store(repo, weather.CURATED_TABLE, weather.WeatherCuratedSchema, make_weather(first, exog_end), "date")
    store(repo, holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, make_holiday(first, exog_end), "date")
    return path


# FIXTURES ---------------------------------------------------------------------
@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    '''Any real HTTP call fails loudly. Tests that need requests.get patch it themselves.'''
    import requests

    def blocked(*args, **kwargs):
        raise RuntimeError(f"network call in a test: {args[:1]}")
    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests.Session, "request", blocked)


@pytest.fixture(autouse=True)
def local_database(monkeypatch):
    '''
    Tests always use temporary SQLite files: a DATABASE_URL left in your shell (e.g. after testing
    against Azure PostgreSQL) must never send the suite to a real server. Tests of the factory set it themselves.
    '''
    from infra import factory
    monkeypatch.delenv("DATABASE_URL", raising=False)
    yield
    factory._engine.cache_clear()                            # engines created by a test don't leak into the next


@pytest.fixture
def repo(tmp_path) -> LocalRepository:
    return LocalRepository(str(tmp_path / "test.db"))


@pytest.fixture
def fixed_db(tmp_path) -> tuple[Path, pd.DataFrame]:
    '''60 days of taxi from 2026-01-01; weather and holidays over the same days. Returns (db, taxi_df).'''
    taxi_df = make_taxi("2026-01-01", 24 * 60)
    return build_db(tmp_path / "fixed.db", taxi_df, taxi_df["time"].max()), taxi_df


@pytest.fixture
def recent_db(tmp_path) -> tuple[Path, pd.DataFrame]:
    '''
    60 days of taxi ending yesterday at 23:00 (TLC months end at 23:00); weather and holidays
    stored 10 days ahead, so a short forecast needs no fetch. Returns (db, taxi_df).
    '''
    end = pd.Timestamp.now().normalize() - pd.Timedelta(hours=1)
    taxi_df = make_taxi(end - pd.Timedelta(hours=24 * 60 - 1), 24 * 60)
    return build_db(tmp_path / "recent.db", taxi_df, pd.Timestamp.now().normalize() + pd.Timedelta(days=10)), taxi_df


@pytest.fixture
def mlflow_store(tmp_path, monkeypatch):
    '''Temporary MLflow tracking store + artifacts (setup_mlflow reads these variables).'''
    import mlflow
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", (tmp_path / "mlartifacts").as_uri())
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    yield tmp_path
    while mlflow.active_run():
        mlflow.end_run()


def with_fetchers(source, **functions):
    '''Copy of a SourceConfig with some functions replaced (fetcher, future_fetcher, transformer).'''
    return replace(source, **functions)
