'''common/domain/holiday.py: names, fetcher (holidays package, offline), transformer, one-hot features.'''
import pandas as pd
import portion as P
import pytest

import common.domain.holiday as holiday
from common.utils import schema_validations
from conftest import make_holiday


@pytest.mark.parametrize("text, expected", [
    ("New Year's Day", "new_year_s_day"),
    ("Christmas Day (observed)", "christmas_day_observed"),
    ("  Labor   Day ", "labor_day"),
    ("Martin Luther King Jr. Day", "martin_luther_king_jr_day"),
])
def test_clean_string(text, expected):
    assert holiday.clean_string(text) == expected


def test_all_holidays():
    assert holiday.ALL_HOLIDAYS == sorted(set(holiday.ALL_HOLIDAYS))
    assert "new_year_s_eve" in holiday.ALL_HOLIDAYS
    assert "christmas_day" in holiday.ALL_HOLIDAYS
    assert "" not in holiday.ALL_HOLIDAYS


def test_fetch_realized_adds_new_years_eve():
    df = holiday.holiday_fetch_realized([2025, 2026])
    eves = df[df["holiday"] == "new_year_s_eve"]["date"].tolist()
    assert eves == [pd.Timestamp("2025-12-31"), pd.Timestamp("2026-12-31")]
    assert df["date"].is_monotonic_increasing
    assert set(df["holiday"]) <= set(holiday.ALL_HOLIDAYS)


def test_fetcher_filters_to_interval():
    df = holiday.holiday_fetcher(P.closed(pd.Timestamp("2026-12-01"), pd.Timestamp("2027-01-05")))
    assert df["holiday"].tolist() == ["christmas_day", "new_year_s_eve", "new_year_s_day"]
    assert schema_validations(df, holiday.HolidayRawSchema).empty


def test_fetcher_empty_interval():
    df = holiday.holiday_fetcher(P.empty())
    assert df.empty and list(df.columns) == ["date", "holiday"]


def test_future_is_fetcher():
    interval = P.closed(pd.Timestamp("2027-07-01"), pd.Timestamp("2027-07-10"))
    pd.testing.assert_frame_equal(holiday.holiday_future(interval), holiday.holiday_fetcher(interval))


def test_transformer_one_row_per_day():
    df = make_holiday("2026-12-20", "2026-12-31")
    assert len(df) == 12
    assert df.set_index("date").loc["2026-12-25", "holiday"] == "christmas_day"
    assert (df["holiday"] == "").sum() == 10                # no holiday: empty string
    assert schema_validations(df, holiday.HolidayCuratedSchema).empty


def test_transformer_interval_without_holiday():
    interval = P.closed(pd.Timestamp("2026-03-02"), pd.Timestamp("2026-03-08"))
    df = holiday.holiday_transformer(holiday.holiday_fetcher(interval), interval)
    assert len(df) == 7 and (df["holiday"] == "").all()


def test_features_columns_are_fixed():
    '''Same columns whatever holidays the frame contains (none here).'''
    df = holiday.holiday_features(make_holiday("2026-03-02", "2026-03-08"))
    assert list(df.columns) == ["date"] + [f"holiday_{h}" for h in holiday.ALL_HOLIDAYS]
    assert (df.drop(columns="date").to_numpy() == 0).all()


def test_features_one_hot():
    df = holiday.holiday_features(make_holiday("2026-12-24", "2026-12-26")).set_index("date")
    assert df.loc["2026-12-25", "holiday_christmas_day"] == 1
    assert df.drop(columns="holiday_christmas_day").to_numpy().sum() == 0
    assert df.sum(axis=1).tolist() == [0, 1, 0]


@pytest.mark.filterwarnings("ignore:Found unknown categories")
def test_features_unknown_holiday_is_ignored():
    df = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "holiday": ["made_up_day"]})
    assert holiday.holiday_features(df).drop(columns="date").to_numpy().sum() == 0
