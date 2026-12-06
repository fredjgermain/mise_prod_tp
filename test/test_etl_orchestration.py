'''etl_orchestration.py: configs, main() with fake fetchers, MLflow runs (temporary store).'''
import mlflow
import pandas as pd
import pytest

import etl_orchestration as orch
from conftest import make_holiday, make_taxi, make_weather
from etl.config import ETLConfig

START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05")


def test_etl_configs_build_etl_config(repo):
    for name in orch.SOURCES:
        config = ETLConfig(**orch.ETL_CONFIGS[name], repo=repo)
        assert config.pipeline_name == f"{name}_pipeline"
        assert config.quarantine_table == "quarantined" and config.report_table == "etl_reports"


def test_tables_cover_every_source():
    names = {t for t, _, _ in orch.TABLES}
    for name in orch.SOURCES:
        assert {orch.ETL_CONFIGS[name]["raw_table"], orch.ETL_CONFIGS[name]["curated_table"]} <= names


def test_cli_interval():
    args = orch.ETLCliDto(start=START, end=END)
    assert args.make_interval().lower == START and args.make_interval().upper == END


@pytest.fixture
def fake_sources(monkeypatch):
    '''Every source fetches synthetic data; taxi can be made to fail.'''
    state = {"taxi_fails": False}

    def taxi_fetcher(interval):
        if state["taxi_fails"]:
            raise ConnectionError("TLC down")
        df = make_taxi(START, 24 * 10)
        return df[df["time"].apply(lambda t: t in interval)].reset_index(drop=True)

    fetchers = {
        "taxi": taxi_fetcher,
        "weather": lambda i: make_weather(i.lower, i.upper),
        "holiday": lambda i: make_holiday(i.lower, i.upper).query("holiday != ''").reset_index(drop=True),
    }
    configs = {name: conf | {"fetcher": fetchers[name]} for name, conf in orch.ETL_CONFIGS.items()}
    monkeypatch.setattr(orch, "ETL_CONFIGS", configs)
    return state


def argv(db):
    return ["--start", str(START.date()), "--end", str(END.date()), "--db", str(db)]


def runs(experiment="taxi-etl") -> pd.DataFrame:
    return mlflow.search_runs(experiment_names=[experiment])


def test_main_success_logs_parent_and_one_run_per_source(tmp_path, mlflow_store, fake_sources):
    assert orch.main(argv(tmp_path / "etl.db")) == 0
    df = runs()
    parent = df[df["tags.stage"] == "etl"]
    children = df[df["tags.source"].notna()]
    assert len(parent) == 1 and parent["tags.status"].item() == "success" and parent["metrics.n_fails"].item() == 0
    assert set(children["tags.source"]) == {"taxi", "weather", "holiday"}
    assert (children["tags.mlflow.parentRunId"] == parent["run_id"].item()).all()
    taxi_run = children[children["tags.source"] == "taxi"].iloc[0]
    assert taxi_run["metrics.n_curated"] == 24 * 4 + 1                    # [Jan 1 00:00, Jan 5 00:00]
    assert taxi_run["metrics.filled_ratio"] == 0
    assert taxi_run["metrics.data_age_days"] > 0
    holiday_run = children[children["tags.source"] == "holiday"].iloc[0]
    assert holiday_run["metrics.filled_ratio"] == pytest.approx(4 / 5)    # 1 holiday, 4 filled days


def test_main_failure_returns_1(tmp_path, mlflow_store, fake_sources):
    fake_sources["taxi_fails"] = True
    assert orch.main(argv(tmp_path / "etl.db") + ["--sources", "taxi", "weather"]) == 1
    df = runs()
    parent = df[df["tags.stage"] == "etl"].iloc[0]
    assert parent["tags.status"] == "failed" and parent["metrics.n_fails"] == 1
    taxi_run = df[df["tags.source"] == "taxi"].iloc[0]
    assert taxi_run["tags.status"] == "failed" and taxi_run["tags.error_type"] == "ExtractionError"


def test_main_reset_calls_reset_db(tmp_path, mlflow_store, fake_sources, monkeypatch):
    calls = []
    monkeypatch.setattr(orch, "reset_db", calls.append)
    db = tmp_path / "etl.db"
    assert orch.main(argv(db) + ["--sources", "weather", "--reset"]) == 0
    assert calls == [db]
