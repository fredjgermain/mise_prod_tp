'''common/utils.py: cut_interval, snap_interval, time_range, schema_validations, split_dataset.'''
import pandas as pd
import pandera.pandas as pa
import portion as P
import pytest
from pandera.typing import Series

from common.utils import cut_interval, schema_validations, snap_interval, split_dataset, time_range

D = pd.Timestamp("2026-01-10")


# snap_interval ----------------------------------------------------------------
@pytest.mark.parametrize("step", ["1D", pd.Timedelta(days=1)])
def test_snap_interval_hourly_to_days(step):
    '''Issue 1: an hourly interval starting mid-day must keep the day it starts in.'''
    snapped = snap_interval(P.closed(pd.Timestamp("2026-12-04 18:00"), pd.Timestamp("2026-12-06 05:00")), step)
    assert snapped == P.closed(pd.Timestamp("2026-12-04"), pd.Timestamp("2026-12-06"))


@pytest.mark.parametrize("interval, step", [
    (P.closed(D, D + pd.Timedelta(days=3)), "1D"),
    (P.closed(D + pd.Timedelta(hours=5), D + pd.Timedelta(hours=9)), "1h"),
])
def test_snap_interval_unchanged_on_its_grid(interval, step):
    assert snap_interval(interval, step) == interval


def test_snap_interval_empty():
    assert snap_interval(P.empty(), "1D").empty


# cut_interval -----------------------------------------------------------------
@pytest.mark.parametrize("step", ["1D", pd.Timedelta(days=1)])
def test_cut_interval_daily(step):
    left, right = cut_interval(P.closed(D, D + pd.Timedelta(days=9)), D + pd.Timedelta(days=4), step)
    assert left == P.closed(D, D + pd.Timedelta(days=4))
    assert right == P.closed(D + pd.Timedelta(days=5), D + pd.Timedelta(days=9))


def test_cut_interval_hourly():
    left, right = cut_interval(P.closed(D, D + pd.Timedelta(hours=10)), D + pd.Timedelta(hours=3), "1h")
    assert left.upper == D + pd.Timedelta(hours=3)
    assert right.lower == D + pd.Timedelta(hours=4)


def test_cut_interval_cut_after_interval():
    interval = P.closed(D, D + pd.Timedelta(days=2))
    left, right = cut_interval(interval, D + pd.Timedelta(days=30), "1D")
    assert left == interval and right.empty


def test_cut_interval_cut_before_interval():
    interval = P.closed(D, D + pd.Timedelta(days=2))
    left, right = cut_interval(interval, D - pd.Timedelta(days=30), "1D")
    assert left.empty and right == interval


# time_range -------------------------------------------------------------------
def test_time_range_hourly_closed():
    times = time_range(P.closed(D, D + pd.Timedelta(hours=5)), "1h")
    assert len(times) == 6 and times[0] == D and times[-1] == D + pd.Timedelta(hours=5)


def test_time_range_respects_open_bounds():
    times = time_range(P.open(D, D + pd.Timedelta(hours=5)), "1h")
    assert list(times) == list(pd.date_range(D + pd.Timedelta(hours=1), periods=4, freq="h"))


def test_time_range_rounds_inward():
    times = time_range(P.closed(D + pd.Timedelta(minutes=30), D + pd.Timedelta(hours=2, minutes=30)), "1h")
    assert list(times) == [D + pd.Timedelta(hours=1), D + pd.Timedelta(hours=2)]


def test_time_range_daily_union():
    interval = P.closed(D, D + pd.Timedelta(days=1)) | P.closed(D + pd.Timedelta(days=5), D + pd.Timedelta(days=6))
    assert len(time_range(interval, "1D")) == 4


def test_time_range_empty():
    assert len(time_range(P.empty(), "1h")) == 0


# schema_validations -----------------------------------------------------------
class _Schema(pa.DataFrameModel):
    x: Series[int] = pa.Field(ge=0)


def test_schema_validations_valid_returns_empty_frame():
    out = schema_validations(pd.DataFrame({"x": [0, 1]}), _Schema)
    assert out.empty and list(out.columns) == ["index", "column", "check", "error_type"]


def test_schema_validations_lists_every_failure():
    out = schema_validations(pd.DataFrame({"x": [1, -1, -2]}), _Schema)
    assert sorted(out["index"].tolist()) == [1, 2]
    assert (out["column"] == "x").all()
    assert (out["error_type"] == "SchemaErrors").all()


def test_schema_validations_missing_column():
    out = schema_validations(pd.DataFrame({"y": [1]}), _Schema)
    assert not out.empty


# split_dataset ----------------------------------------------------------------
def test_split_dataset_at_split_time():
    df = pd.DataFrame({"time": pd.date_range(D, periods=10, freq="h"), "Y": range(10)})
    train, test = split_dataset(df, D + pd.Timedelta(hours=6))
    assert len(train) == 6 and len(test) == 4
    assert test["time"].min() == D + pd.Timedelta(hours=6)
