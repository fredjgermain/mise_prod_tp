'''domain/holiday.py: clean_string, fetchers (holidays package, offline), transformer, features, schemas.'''
import pandas as pd
import portion as P

import domain.holiday as holiday
from common.utils import schema_validations

D = pd.Timestamp("2026-12-20")
DAY = pd.Timedelta(days=1)


def test_clean_string():
    assert holiday.clean_string("New Year's Day (observed)") == "new_year_s_day_observed"
    assert holiday.clean_string("  Christmas Day ") == "christmas_day"


def test_all_holidays_sorted_and_contains_new_years_eve():
    assert holiday.ALL_HOLIDAYS == sorted(set(holiday.ALL_HOLIDAYS))
    assert {"new_year_s_eve", "christmas_day", "independence_day"} <= set(holiday.ALL_HOLIDAYS)


def test_holiday_fetch_realized_adds_new_years_eve():
    df = holiday.holiday_fetch_realized([2026])
    assert df["date"].is_monotonic_increasing
    assert df.loc[df["date"] == pd.Timestamp("2026-12-31"), "holiday"].item() == "new_year_s_eve"
    assert df.loc[df["date"] == pd.Timestamp("2026-12-25"), "holiday"].item() == "christmas_day"


def test_holiday_fetcher_filters_to_interval_across_years():
    df = holiday.holiday_fetcher(P.closed(D, pd.Timestamp("2027-01-02")))
    assert df["date"].tolist() == [pd.Timestamp("2026-12-25"), pd.Timestamp("2026-12-31"), pd.Timestamp("2027-01-01")]


def test_holiday_fetcher_empty():
    df = holiday.holiday_fetcher(P.empty())
    assert df.empty and list(df.columns) == ["date", "holiday"]


def test_holiday_future_is_fetcher():
    interval = P.closed(D, D + 10 * DAY)
    assert holiday.holiday_future(interval).equals(holiday.holiday_fetcher(interval))


def test_holiday_transformer_one_row_per_day():
    interval = P.closed(D, D + 6 * DAY)
    out = holiday.holiday_transformer(holiday.holiday_fetcher(interval), interval)
    assert out["date"].tolist() == list(pd.date_range(D, periods=7, freq="D"))
    assert out.loc[out["date"] == pd.Timestamp("2026-12-25"), "holiday"].item() == "christmas_day"
    assert (out.loc[out["date"] != pd.Timestamp("2026-12-25"), "holiday"] == "").all()
    assert schema_validations(out, holiday.HolidayCuratedSchema).empty


def test_holiday_transformer_without_holidays():
    interval = P.closed(pd.Timestamp("2026-03-02"), pd.Timestamp("2026-03-04"))
    out = holiday.holiday_transformer(holiday.holiday_fetcher(interval), interval)
    assert len(out) == 3 and (out["holiday"] == "").all()


def test_holiday_features_fixed_columns():
    a = P.closed(D, D + 6 * DAY)
    b = P.closed(pd.Timestamp("2026-03-02"), pd.Timestamp("2026-03-04"))
    fa = holiday.holiday_features(holiday.holiday_transformer(holiday.holiday_fetcher(a), a))
    fb = holiday.holiday_features(holiday.holiday_transformer(holiday.holiday_fetcher(b), b))
    assert list(fa.columns) == list(fb.columns) == ["date", *[f"holiday_{h}" for h in holiday.ALL_HOLIDAYS]]
    assert fa.loc[fa["date"] == pd.Timestamp("2026-12-25"), "holiday_christmas_day"].item() == 1
    assert fa.drop(columns="date").to_numpy().sum() == 1
    assert fb.drop(columns="date").to_numpy().sum() == 0


def test_curated_schema_rejects_gap():
    interval = P.closed(D, D + 6 * DAY)
    out = holiday.holiday_transformer(holiday.holiday_fetcher(interval), interval).drop(index=2)
    assert not schema_validations(out, holiday.HolidayCuratedSchema).empty
    assert schema_validations(out, holiday.HolidayRawSchema).empty
