'''etl/: helpers, errors, report, and ETLPipeline end to end (taxi config, fake fetcher, temporary database).'''
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import portion as P
import pytest

import etl.quarantine as quarantine
import etl.report as report
from common.domain.configs import TAXI_CONFIG
from etl.errors import ETLError, ExtractionError, LoadingError, TransformationError
from etl.pipeline import ETLConfig, ETLPipeline, to_quarantine, to_records
from etl.report import ETLReport
from init_db import init_repo
from conftest import make_taxi

H = pd.Timedelta(hours=1)
T0 = pd.Timestamp("2026-01-01 00:00")


# HELPERS ----------------------------------------------------------------------
def test_to_records_converts_missing_to_none():
    df = pd.DataFrame({"a": [1.0, np.nan], "t": [T0, pd.NaT], "s": ["x", None]})
    assert to_records(df) == [{"a": 1.0, "t": T0, "s": "x"}, {"a": None, "t": None, "s": None}]


def test_to_quarantine_one_record_per_invalid_row():
    data = pd.DataFrame({"Y": [1, -1, -2]})
    invalids = pd.DataFrame({"index": [1, 2, 2], "column": ["Y", "Y", "date"],
                             "check": ["ge(0)", "ge(0)", "missing"]})
    q = to_quarantine(data, invalids, "run-1")
    assert list(q.columns) == ["qid", "run_id", "payload", "error"]
    assert len(q) == 2                                         # errors of row 2 are joined
    assert q["qid"].is_unique and (q["run_id"] == "run-1").all()
    assert json.loads(q.iloc[0]["payload"]) == {"Y": -1}
    assert q.iloc[1]["error"] == "Y: ge(0); date: missing"


def test_to_quarantine_frame_wide_error_has_empty_payload():
    data = pd.DataFrame({"Y": [1, 2]})
    invalids = pd.DataFrame({"index": [None], "column": ["date"], "check": ["dates_sorted"]})
    q = to_quarantine(data, invalids, "run-1")
    assert len(q) == 1 and json.loads(q.iloc[0]["payload"]) == {}


def test_to_quarantine_no_invalids():
    data = pd.DataFrame({"Y": [1]})
    assert to_quarantine(data, pd.DataFrame(columns=["index", "column", "check"]), "r").empty


# ERRORS -----------------------------------------------------------------------
def test_error_str_with_details_and_cause():
    try:
        try:
            raise ValueError("boom")
        except ValueError as e:
            raise ExtractionError(table="raw_taxi", n_rows=3) from e
    except ETLError as err:
        text = str(err)
    assert text.startswith("[Extraction] could not fetch or store raw data (table=raw_taxi, n_rows=3)")
    assert "caused by ValueError: boom" in text


@pytest.mark.parametrize("cls, stage", [
    (ExtractionError, "Extraction"), (TransformationError, "Transformation"), (LoadingError, "Loading"),
])
def test_error_stages(cls, stage):
    err = cls("custom message")
    assert isinstance(err, ETLError)
    assert str(err) == f"[{stage}] custom message"


# PIPELINE ---------------------------------------------------------------------
TABLES = [
    (TAXI_CONFIG.raw_table, TAXI_CONFIG.raw_schema, [TAXI_CONFIG.time_field]),
    (TAXI_CONFIG.curated_table, TAXI_CONFIG.curated_schema, [TAXI_CONFIG.time_field]),
    (quarantine.QUARANTINE_TABLE, quarantine.QuarantineSchema, [quarantine.QUARANTINE_PK]),
    (report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK]),
]


class FakeFetcher:
    '''Hourly taxi rows for every hour of the interval (open bounds respected); records each call.'''
    def __init__(self, drop_hours=(), negative_hours=()):
        self.calls = []
        self.drop_hours = set(drop_hours)
        self.negative_hours = set(negative_hours)

    def __call__(self, interval):
        self.calls.append(interval)
        hours = [h for i in interval
                 for h in pd.date_range(pd.Timestamp(i.lower).ceil("h"), pd.Timestamp(i.upper).floor("h"), freq="h")
                 if h in interval and h not in self.drop_hours]
        df = pd.DataFrame({"date": pd.DatetimeIndex(hours), "Y": 10})
        df.loc[df["date"].isin(self.negative_hours), "Y"] = -5
        return df


@pytest.fixture
def etl(tmp_path):
    '''Returns make(fetcher=..., transformer=...) -> (pipeline, repo).'''
    repo = init_repo(tmp_path / "etl.db", TABLES)

    def make(fetcher, transformer=None):
        config = ETLConfig(**asdict(TAXI_CONFIG), quarantine_table=quarantine.QUARANTINE_TABLE,
                           report_table=report.REPORT_TABLE, repo=repo)
        config = replace(config, fetcher=fetcher, transformer=transformer or config.transformer)
        return ETLPipeline(config), repo
    return make


def _interval(hours: int):
    return P.closed(T0, T0 + (hours - 1) * H)


def test_run_success(etl):
    fetcher = FakeFetcher()
    pipeline, repo = etl(fetcher)
    result = pipeline.run(_interval(48))

    assert result.error is None
    assert (result.n_fetched, result.n_raw, result.n_curated, result.n_quarantined) == (48, 48, 48, 0)
    assert len(repo.read(TAXI_CONFIG.curated_table)) == 48
    saved = repo.read(report.REPORT_TABLE)
    assert len(saved) == 1 and saved[0]["status"] == "success" and saved[0]["run_id"] == result.run_id


def test_run_fetches_only_missing_hours(etl):
    fetcher = FakeFetcher()
    pipeline, repo = etl(fetcher)
    pipeline.run(_interval(24))
    result = pipeline.run(_interval(48))

    assert fetcher.calls[1] == P.openclosed(T0 + 23 * H, T0 + 47 * H)
    assert result.n_fetched == 24
    assert result.n_raw == 48
    assert len(repo.read(TAXI_CONFIG.curated_table)) == 48


def test_run_nothing_missing_does_not_fetch(etl):
    fetcher = FakeFetcher()
    pipeline, _ = etl(fetcher)
    pipeline.run(_interval(24))
    result = pipeline.run(_interval(24))

    assert len(fetcher.calls) == 1
    assert result.error is None and result.n_fetched == 0 and result.n_raw == 24


def test_run_refresh_raw_fetches_everything(etl):
    fetcher = FakeFetcher()
    pipeline, _ = etl(fetcher)
    pipeline.run(_interval(24))
    result = pipeline.run(_interval(24), refresh_raw=True)

    assert fetcher.calls[1] == _interval(24)
    assert result.n_fetched == 24


def test_run_fills_missing_hours(etl):
    pipeline, repo = etl(FakeFetcher(drop_hours=[T0 + 5 * H]))
    result = pipeline.run(_interval(24))

    assert (result.n_raw, result.n_curated) == (23, 24)
    curated = {r["date"]: r["Y"] for r in repo.read(TAXI_CONFIG.curated_table)}
    assert curated[T0 + 5 * H] == 0


def test_run_extraction_error(etl):
    def failing(interval):
        raise ConnectionError("API down")

    pipeline, repo = etl(failing)
    result = pipeline.run(_interval(24))

    assert isinstance(result.error, ExtractionError)
    assert isinstance(result.error.__cause__, ConnectionError)
    assert repo.read(TAXI_CONFIG.curated_table) == []
    assert repo.read(report.REPORT_TABLE)[0]["status"] == "failed"
    assert "FAILED" in str(result)


def test_run_raw_validation_failure_quarantines(etl):
    pipeline, repo = etl(FakeFetcher(negative_hours=[T0 + 3 * H]))
    result = pipeline.run(_interval(24))

    assert isinstance(result.error, TransformationError)
    assert result.n_quarantined == 1
    rows = repo.read(quarantine.QUARANTINE_TABLE)
    assert len(rows) == 1 and rows[0]["run_id"] == result.run_id
    assert json.loads(rows[0]["payload"])["Y"] == -5
    assert repo.read(TAXI_CONFIG.curated_table) == []           # nothing loaded


def test_run_transformer_exception(etl):
    def broken(data, interval):
        raise KeyError("date")

    pipeline, repo = etl(FakeFetcher(), transformer=broken)
    result = pipeline.run(_interval(24))

    assert isinstance(result.error, TransformationError)
    assert isinstance(result.error.__cause__, KeyError)
    assert repo.read(TAXI_CONFIG.curated_table) == []


@pytest.mark.xfail(reason="BUG etl/pipeline.py _transformation: post-validation quarantines trf.loc[invalids.index] "
                          "(positions in the failure table, raw rows) instead of to_quarantine(trf, invalids, run_id)",
                   strict=True)
def test_run_curated_validation_failure_quarantines(etl):
    def bad_transformer(data, interval):
        trf = TAXI_CONFIG.transformer(data, interval)
        trf.loc[10, "Y"] = -1                                   # invalid curated row
        return trf

    pipeline, repo = etl(FakeFetcher(), transformer=bad_transformer)
    result = pipeline.run(_interval(24))

    assert isinstance(result.error, TransformationError)
    assert result.n_quarantined == 1
    rows = repo.read(quarantine.QUARANTINE_TABLE)
    assert len(rows) == 1 and json.loads(rows[0]["payload"])["Y"] == -1


def test_run_empty_fetch_is_success(etl):
    pipeline, repo = etl(lambda interval: pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "Y": pd.Series(dtype=int)}))
    result = pipeline.run(_interval(24))
    assert result.error is None and result.n_raw == 0 and result.n_curated == 0


# REPORT -----------------------------------------------------------------------
def test_report_str(etl):
    pipeline, _ = etl(FakeFetcher())
    text = str(pipeline.run(_interval(24)))
    assert text.startswith("-- taxi_pipeline | OK |")
    assert "interval  [2026-01-01 00:00,2026-01-01 23:00]" in text
    assert "rows      fetched 24 | raw 24 | curated 24 | quarantined 0" in text
    assert "tables    raw_taxi -> curated_taxi" in text


def test_report_record_matches_schema(etl):
    pipeline, _ = etl(FakeFetcher())
    result = pipeline.run(_interval(24))
    record = pipeline._report_record(result)
    assert record["interval"] == "[2026-01-01T00:00:00,2026-01-01T23:00:00]"
    assert record["raw_schema"] == "TaxiRawSchema"
    assert (record["status"], record["error_type"], record["error"]) == ("success", None, None)
    assert set(record) == set(report.ETLReportSchema.to_schema().columns)


def test_report_fields():
    assert {"run_id", "interval", "n_fetched", "n_raw", "n_curated", "n_quarantined", "error"} <= set(ETLReport.__dataclass_fields__)
