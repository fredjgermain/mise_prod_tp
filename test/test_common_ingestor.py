'''common/ingestor.py: Ingestor over a temporary SQLite database (future fetchers are fakes).'''
import pandas as pd
import portion as P
import pytest

import domain.taxi as taxi
from common.ingestor import Ingestor
from conftest import make_taxi, make_weather, store, with_fetchers
from domain.sources import HOLIDAY_SOURCE, TAXI_SOURCE, WEATHER_SOURCE

H = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
LAST_STORED_DAY = pd.Timestamp("2026-03-01")            # fixed_db: 60 days from 2026-01-01


def test_ingest_curated_sorted_with_interval(fixed_db):
    db, taxi_df = fixed_db
    df, interval = Ingestor(db, TAXI_SOURCE).ingest_curated()
    assert len(df) == len(taxi_df)
    assert df["time"].is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(df["time"])
    assert interval == P.closed(taxi_df["time"].min(), taxi_df["time"].max())


def test_ingest_curated_daily_sources(fixed_db):
    db, taxi_df = fixed_db
    for source in (WEATHER_SOURCE, HOLIDAY_SOURCE):
        df, interval = Ingestor(db, source).ingest_curated()
        assert interval == P.closed(taxi_df["time"].min().normalize(), LAST_STORED_DAY)
        assert len(df) == 60


@pytest.mark.xfail(strict=True, reason="BUG: an empty table gives a frame without columns, which fails validation; "
                                       "_ingest_table returns P.empty() for it, but ingest_curated raises before")
def test_ingest_curated_empty_table(repo, tmp_path):
    repo.create_table(taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, ["time"])
    df, interval = Ingestor(tmp_path / "test.db", TAXI_SOURCE).ingest_curated()
    assert df.empty and interval.empty


def test_ingest_raw(repo, tmp_path):
    raw = make_taxi("2026-01-01", 48)
    store(repo, taxi.RAW_TABLE, taxi.TaxiRawSchema, raw, "time")
    df, interval = Ingestor(tmp_path / "test.db", TAXI_SOURCE).ingest_raw()
    assert len(df) == 48 and interval.upper == raw["time"].max()


def test_ingest_curated_invalid_data_raises(repo, tmp_path):
    bad = make_taxi("2026-01-01", 48).drop(index=10)            # one hour missing: not continuous
    store(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, bad, "time")
    with pytest.raises(ValueError, match="validation failed"):
        Ingestor(tmp_path / "test.db", TAXI_SOURCE).ingest_curated()


def test_ingest_stored_part_only(fixed_db):
    db, _ = fixed_db
    start = pd.Timestamp("2026-01-10")
    df = Ingestor(db, WEATHER_SOURCE).ingest(P.closed(start, start + 4 * DAY))
    assert df["date"].tolist() == list(pd.date_range(start, periods=5, freq="D"))


def test_ingest_stored_plus_future(fixed_db):
    db, _ = fixed_db
    calls = []

    def fake_future(interval):
        calls.append(interval)
        return make_weather(pd.Timestamp(interval.lower), pd.Timestamp(interval.upper), seed=1)

    source = with_fetchers(WEATHER_SOURCE, future_fetcher=fake_future)
    df = Ingestor(db, source).ingest(P.closed(LAST_STORED_DAY - 2 * DAY, LAST_STORED_DAY + 3 * DAY))
    assert len(df) == 6 and df["date"].is_unique and df["date"].is_monotonic_increasing
    assert calls == [P.closed(LAST_STORED_DAY + DAY, LAST_STORED_DAY + 3 * DAY)]     # only days after the stored ones


def test_ingest_block_future_does_not_fetch(fixed_db):
    db, _ = fixed_db

    def fail(_):
        raise AssertionError("future fetcher called")

    source = with_fetchers(WEATHER_SOURCE, future_fetcher=fail)
    df = Ingestor(db, source).ingest(P.closed(LAST_STORED_DAY - 2 * DAY, LAST_STORED_DAY + 3 * DAY), block_future=True)
    assert df["date"].max() == LAST_STORED_DAY


def test_ingest_future_is_transformed(fixed_db):
    '''fetch_future applies the transformer: a day missing from the forecast is filled.'''
    db, _ = fixed_db

    def gappy_future(interval):
        days = make_weather(pd.Timestamp(interval.lower), pd.Timestamp(interval.upper))
        return days.drop(index=1).reset_index(drop=True)

    source = with_fetchers(WEATHER_SOURCE, future_fetcher=gappy_future)
    df = Ingestor(db, source).ingest(P.closed(LAST_STORED_DAY - DAY, LAST_STORED_DAY + 4 * DAY))
    assert len(df) == 6 and df["date"].is_unique


def test_ingest_taxi_future_placeholders(fixed_db):
    db, taxi_df = fixed_db
    last = taxi_df["time"].max()
    df = Ingestor(db, TAXI_SOURCE).ingest(P.closed(last - 2 * H, last + 3 * H))
    assert len(df) == 6
    assert (df.tail(3)["Y"] == 0).all()                        # placeholders at the schema default


@pytest.mark.xfail(strict=True, reason="BUG: ingest() calls pd.concat([]) when the whole interval is after the "
                                       "stored data and block_future=True (forecasting --no-fetch-future)")
def test_ingest_block_future_after_stored_data_returns_empty(fixed_db):
    db, _ = fixed_db
    after = pd.Timestamp("2026-04-01")
    df = Ingestor(db, WEATHER_SOURCE).ingest(P.closed(after, after + DAY), block_future=True)
    assert df.empty


def test_fetch_historic_sorts(fixed_db):
    db, _ = fixed_db
    shuffled = make_taxi("2026-01-01", 5).sample(frac=1, random_state=0)
    source = with_fetchers(TAXI_SOURCE, fetcher=lambda interval: shuffled)
    df = Ingestor(db, source).fetch_historic(P.closed(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")))
    assert df["time"].is_monotonic_increasing and list(df.index) == list(range(5))
