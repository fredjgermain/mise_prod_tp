'''etl/: helpers, errors, report, and ETLPipeline end to end (taxi config, fake fetcher, temporary database).'''
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import portion as P
import pytest

import etl.quarantine as quarantine
import etl.report as report
from conftest import make_taxi
from domain.sources import TAXI_SOURCE
from etl.config import ETLConfig
from etl.errors import ETLError, ExtractionError, LoadingError, TransformationError
from etl.pipeline import ETLPipeline, to_quarantine, to_records
from init_db import init_repo, reset_db

H = pd.Timedelta(hours=1)
T0 = pd.Timestamp("2026-01-01 00:00")


# HELPERS ----------------------------------------------------------------------
def test_to_records_converts_missing_to_none():
    df = pd.DataFrame({"a": [1.0, np.nan], "t": [T0, pd.NaT], "s": ["x", None]})
    assert to_records(df) == [{"a": 1.0, "t": T0, "s": "x"}, {"a": None, "t": None, "s": None}]


def test_to_quarantine_one_record_per_invalid_row():
    data = pd.DataFrame({"Y": [1, -1, -2]})
    invalids = pd.DataFrame({"index": [1, 2, 2], "column": ["Y", "Y", "time"], "check": ["ge(0)", "ge(0)", "missing"]})
    q = to_quarantine(data, invalids, "run-1")
    assert list(q.columns) == ["qid", "run_id", "payload", "error"]
    assert len(q) == 2                                               # errors of row 2 are joined
    assert q["qid"].is_unique and (q["run_id"] == "run-1").all()
    assert json.loads(q.iloc[0]["payload"]) == {"Y": -1}
    assert q.iloc[1]["error"] == "Y: ge(0); time: missing"


def test_to_quarantine_frame_wide_error_has_empty_payload():
    data = pd.DataFrame({"Y": [1, 2]})
    invalids = pd.DataFrame({"index": [None], "column": ["time"], "check": ["dates_sorted"]})
    q = to_quarantine(data, invalids, "run-1")
    assert len(q) == 1 and json.loads(q.iloc[0]["payload"]) == {}


def test_to_quarantine_no_invalids():
    assert to_quarantine(pd.DataFrame({"Y": [1]}), pd.DataFrame(columns=["index", "column", "check"]), "r").empty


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
    assert isinstance(err, ETLError) and str(err) == f"[{stage}] custom message"


# init_db ----------------------------------------------------------------------
def test_init_repo_creates_tables_and_reset_deletes(tmp_path):
    db = tmp_path / "x.db"
    repo = init_repo(db, [(report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK])])
    assert repo.has_table(report.REPORT_TABLE) and db.exists()
    repo.engine.dispose()
    reset_db(db)
    assert not db.exists()
    reset_db(db)                                                     # missing file: no error


def test_reset_db_refuses_with_database_url(tmp_path, monkeypatch):
    '''--reset must never touch the server database (Azure): it only deletes the local SQLite file.'''
    db = tmp_path / "x.db"
    db.write_bytes(b"")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@db.example.test:5432/taxi")
    with pytest.raises(ValueError, match="DATABASE_URL"):
        reset_db(db)
    assert db.exists()


def test_init_repo_uses_database_url(tmp_path, monkeypatch):
    '''With DATABASE_URL, the tables are created in that database and the --db path is ignored.'''
    server = tmp_path / "server.db"                                  # any SQLAlchemy URL stands in for PostgreSQL
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{server.as_posix()}")
    repo = init_repo(tmp_path / "ignored.db", [(report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK])])
    assert repo.has_table(report.REPORT_TABLE)
    assert server.exists() and not (tmp_path / "ignored.db").exists()


# PIPELINE ---------------------------------------------------------------------
TABLES = [
    (TAXI_SOURCE.raw_table, TAXI_SOURCE.raw_schema, ["time"]),
    (TAXI_SOURCE.curated_table, TAXI_SOURCE.curated_schema, ["time"]),
    (quarantine.QUARANTINE_TABLE, quarantine.QuarantineSchema, [quarantine.QUARANTINE_PK]),
    (report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK]),
]


class FakeFetcher:
    '''Hourly taxi rows over the asked interval, minus `drop` hours; records each call.'''
    def __init__(self, drop=(), transform=None):
        self.calls, self.drop, self.transform = [], set(drop), transform

    def __call__(self, interval):
        self.calls.append(interval)
        hours = [t for t in pd.date_range(pd.Timestamp(interval.lower).ceil("h"), pd.Timestamp(interval.upper), freq="h")
                 if t in interval and t not in self.drop]
        df = make_taxi(T0, 24 * 30)
        df = df[df["time"].isin(hours)].reset_index(drop=True)
        return self.transform(df) if self.transform else df


def make_pipeline(tmp_path, fetcher, **overrides) -> ETLPipeline:
    repo = init_repo(tmp_path / "etl.db", TABLES)
    config = ETLConfig(**(asdict(TAXI_SOURCE) | {"fetcher": fetcher} | overrides),
                       pipeline_name="taxi_pipeline", quarantine_table=quarantine.QUARANTINE_TABLE,
                       report_table=report.REPORT_TABLE, repo=repo)
    return ETLPipeline(config)


INTERVAL = P.closed(T0, T0 + 47 * H)


def test_run_success_fills_gaps_and_saves_report(tmp_path):
    fetcher = FakeFetcher(drop={T0 + 5 * H, T0 + 6 * H})
    pipeline = make_pipeline(tmp_path, fetcher)
    result = pipeline.run(INTERVAL)
    assert result.error is None
    assert (result.n_fetched, result.n_raw, result.n_curated, result.n_quarantined) == (46, 46, 48, 0)

    repo = pipeline.config.repo
    curated = pd.DataFrame(repo.read(TAXI_SOURCE.curated_table))
    assert len(curated) == 48 and curated.loc[pd.to_datetime(curated["time"]) == T0 + 5 * H, "Y"].item() == 0

    saved = repo.read(report.REPORT_TABLE)
    assert len(saved) == 1 and saved[0]["status"] == "success" and saved[0]["run_id"] == result.run_id
    assert saved[0]["raw_schema"] == "TaxiRawSchema"


def test_run_fetches_only_missing_interval(tmp_path):
    fetcher = FakeFetcher()
    pipeline = make_pipeline(tmp_path, fetcher)
    pipeline.run(INTERVAL)
    result = pipeline.run(P.closed(T0, T0 + 71 * H))
    assert fetcher.calls[1] == P.openclosed(T0 + 47 * H, T0 + 71 * H)
    assert result.n_fetched == 24 and result.n_raw == 72


def test_run_nothing_missing_fetches_nothing(tmp_path):
    fetcher = FakeFetcher()
    pipeline = make_pipeline(tmp_path, fetcher)
    pipeline.run(INTERVAL)
    result = pipeline.run(INTERVAL)
    assert len(fetcher.calls) == 1 and result.n_fetched == 0 and result.error is None


def test_run_refresh_raw_refetches_everything(tmp_path):
    fetcher = FakeFetcher()
    pipeline = make_pipeline(tmp_path, fetcher)
    pipeline.run(INTERVAL)
    pipeline.run(INTERVAL, refresh_raw=True)
    assert fetcher.calls[1] == INTERVAL


def test_run_extraction_error(tmp_path):
    def broken(interval):
        raise ConnectionError("down")

    result = make_pipeline(tmp_path, broken).run(INTERVAL)
    assert isinstance(result.error, ExtractionError) and isinstance(result.error.__cause__, ConnectionError)
    assert "FAILED" in str(result)


def test_run_pre_validation_quarantines_invalid_rows(tmp_path):
    def negative(df):
        df.loc[3, "Y"] = -1
        return df

    pipeline = make_pipeline(tmp_path, FakeFetcher(transform=negative))
    result = pipeline.run(INTERVAL)
    assert isinstance(result.error, TransformationError) and result.n_quarantined == 1
    rows = pipeline.config.repo.read(quarantine.QUARANTINE_TABLE)
    assert len(rows) == 1 and rows[0]["run_id"] == result.run_id and "Y" in rows[0]["error"]
    assert pipeline.config.repo.read(TAXI_SOURCE.curated_table) == []           # nothing loaded


def test_run_transformer_error(tmp_path):
    def broken(data, interval):
        raise KeyError("x")

    result = make_pipeline(tmp_path, FakeFetcher(), transformer=broken).run(INTERVAL)
    assert isinstance(result.error, TransformationError) and "transformation" in str(result.error)


def test_run_post_validation_quarantines_with_payload(tmp_path):
    def negative_after(data, interval):
        out = TAXI_SOURCE.transformer(data, interval)
        out.loc[3, "Y"] = -1
        return out

    pipeline = make_pipeline(tmp_path, FakeFetcher(), transformer=negative_after)
    result = pipeline.run(INTERVAL)
    assert isinstance(result.error, TransformationError)
    rows = pipeline.config.repo.read(quarantine.QUARANTINE_TABLE)
    assert len(rows) == 1 and json.loads(rows[0]["payload"])["Y"] == -1


def test_run_loading_error(tmp_path):
    pipeline = make_pipeline(tmp_path, FakeFetcher())
    pipeline = ETLPipeline(replace(pipeline.config, curated_table="no_such_table_without_pk"))
    pipeline.config.repo.create("no_such_table_without_pk", [{"time": T0, "Y": 1}])   # no primary key: upsert fails
    result = pipeline.run(INTERVAL)
    assert isinstance(result.error, LoadingError)


def test_report_save_failure_does_not_raise(tmp_path, capsys):
    pipeline = make_pipeline(tmp_path, FakeFetcher())
    pipeline = ETLPipeline(replace(pipeline.config, report_table="missing_report_table"))
    result = pipeline.run(INTERVAL)
    assert result.error is None and "could not save report" in capsys.readouterr().out


def test_report_str():
    pipeline_report = report.ETLReport(
        run_id="abcdef123456", interval=INTERVAL, start_time=T0, end_time=T0, duration_s=1.5,
        n_fetched=1, n_raw=2, n_curated=3, n_quarantined=0, pipeline_name="taxi_pipeline",
        time_field="time", time_delta="1h", raw_table="raw_taxi", curated_table="curated_taxi",
        quarantine_table="quarantined", raw_schema=TAXI_SOURCE.raw_schema, curated_schema=TAXI_SOURCE.curated_schema,
        error=LoadingError(table="curated_taxi"))
    text = str(pipeline_report)
    assert "taxi_pipeline | FAILED | 1.50 s | run abcdef12" in text
    assert "fetched 1 | raw 2 | curated 3 | quarantined 0" in text and "[Loading]" in text
