'''common/app and common/utils: config dataclass, repository port, split and validation helpers.'''
from dataclasses import fields

import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.typing import Series

from common.app.domainconfig import DomainConfig
from common.app.ports import IRepository, IRepositoryError
from common.domain.configs import HOLIDAY_CONFIG, TAXI_CONFIG, WEATHER_CONFIG
from common.infra.local_repository import LocalRepository, LocalRepositoryError
from common.utils import schema_validations, split_dataset


# DomainConfig ---------------------------------------------------------------------
def test_domain_config_fields():
    names = {f.name for f in fields(DomainConfig)}
    assert names == {"pipeline_name", "time_field", "time_delta", "raw_table", "curated_table",
                     "fetcher", "transformer", "raw_schema", "curated_schema"}


@pytest.mark.parametrize("config", [WEATHER_CONFIG, TAXI_CONFIG, HOLIDAY_CONFIG])
def test_domain_configs_are_complete(config):
    assert config.time_field == "date"
    assert config.raw_table != config.curated_table
    assert callable(config.fetcher) and callable(config.transformer)
    assert issubclass(config.raw_schema, pa.DataFrameModel)
    assert issubclass(config.curated_schema, pa.DataFrameModel)


def test_domain_config_tables_are_unique():
    tables = [t for c in (WEATHER_CONFIG, TAXI_CONFIG, HOLIDAY_CONFIG) for t in (c.raw_table, c.curated_table)]
    assert len(tables) == len(set(tables))


# Ports ----------------------------------------------------------------------------
def test_local_repository_implements_port():
    assert issubclass(LocalRepository, IRepository)
    assert issubclass(LocalRepositoryError, IRepositoryError)


@pytest.mark.parametrize("method", ["has_table", "create_table", "create", "read", "update", "upsert", "delete"])
def test_port_declares_method(method):
    assert callable(getattr(IRepository, method))


# split_dataset --------------------------------------------------------------------
def test_split_dataset_at_split_time():
    df = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=10, freq="h"), "Y": range(10)})
    split = pd.Timestamp("2026-01-01 04:00")
    train, test = split_dataset(df, split)
    assert train["time"].max() < split
    assert test["time"].min() == split                 # the split hour goes to the test set
    assert len(train) + len(test) == len(df)


def test_split_dataset_returns_copies():
    df = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=4, freq="h"), "Y": range(4)})
    train, _ = split_dataset(df, pd.Timestamp("2026-01-01 02:00"))
    train.loc[train.index[0], "Y"] = 99
    assert df.loc[0, "Y"] == 0


# schema_validations ---------------------------------------------------------------
class _Schema(pa.DataFrameModel):
    x: Series[int] = pa.Field(ge=0)


def test_schema_validations_valid_frame_is_empty():
    invalids = schema_validations(pd.DataFrame({"x": [0, 1, 2]}), _Schema)
    assert invalids.empty
    assert list(invalids.columns) == ["index", "column", "check", "error_type"]


def test_schema_validations_reports_each_failure():
    invalids = schema_validations(pd.DataFrame({"x": [1, -1, -2]}), _Schema)
    assert sorted(invalids["index"].tolist()) == [1, 2]
    assert set(invalids["column"]) == {"x"}
    assert set(invalids["error_type"]) == {"SchemaErrors"}


def test_schema_validations_missing_column():
    invalids = schema_validations(pd.DataFrame({"y": [1]}), _Schema)
    assert not invalids.empty
