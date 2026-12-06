'''infra/: LocalRepository (SQLite file) and Repository (SQLAlchemy engine; tested on SQLite, without upsert).'''
import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.typing import Series
from sqlalchemy import column as c
from sqlalchemy import create_engine, inspect

from infra.local_repository import LocalRepository, LocalRepositoryError
from infra.repository import Repository

T0 = pd.Timestamp("2026-01-01").to_pydatetime()


class _Schema(pa.DataFrameModel):
    time: Series[pa.DateTime]
    Y: Series[int]
    x: Series[float]
    flag: Series[bool]
    name: Series[str]


ROWS = [{"time": T0, "Y": 1, "x": 0.5, "flag": True, "name": "a"},
        {"time": T0.replace(hour=1), "Y": 2, "x": 1.5, "flag": False, "name": "b"}]


@pytest.fixture
def table(repo):
    repo.create_table("t", _Schema, ["time"])
    repo.upsert("t", ROWS)
    return repo


# LocalRepository --------------------------------------------------------------
def test_create_table_types_and_pk(repo):
    repo.create_table("t", _Schema, ["time"])
    cols = {col["name"]: (str(col["type"]), col["primary_key"]) for col in inspect(repo.engine).get_columns("t")}
    assert cols["time"] == ("DATETIME", 1)
    assert cols["Y"][0] == "INTEGER" and cols["x"][0] == "FLOAT" and cols["flag"][0] == "BOOLEAN"
    assert cols["name"][0] == "VARCHAR"


def test_create_table_is_idempotent(repo):
    repo.create_table("t", _Schema, ["time"])
    repo.create_table("t", _Schema, ["time"])
    assert repo.has_table("t")


def test_has_table(repo):
    assert not repo.has_table("t")


def test_read_roundtrip_types(table):
    rows = table.read("t")
    assert rows == ROWS
    assert all(type(k) is str for k in rows[0])                  # plain str keys (sklearn feature names)


def test_read_columns_and_filter(table):
    assert table.read("t", columns=["Y"]) == [{"Y": 1}, {"Y": 2}]
    assert [r["name"] for r in table.read("t", c("Y") > 1)] == ["b"]


def test_upsert_updates_on_conflict(table):
    table.upsert("t", [{**ROWS[0], "Y": 10}, {**ROWS[1], "time": T0.replace(hour=2), "Y": 3}])
    assert [r["Y"] for r in table.read("t")] == [10, 2, 3]


def test_upsert_returns_rows_and_empty(table):
    assert table.upsert("t", []) == []
    assert len(table.upsert("t", [ROWS[0]])) == 1


def test_update_and_delete(table):
    assert table.update("t", c("Y") == 1, {"name": "z"})[0]["name"] == "z"
    assert len(table.delete("t", c("Y") == 2)) == 1
    assert len(table.read("t")) == 1
    table.delete("t")
    assert table.read("t") == []


def test_create_infers_table(repo):
    repo.create("auto", [{"a": 1, "b": "x"}])
    assert repo.read("auto") == [{"a": 1, "b": "x"}]


def test_upsert_without_pk_raises(repo):
    repo.create("auto", [{"a": 1}])
    with pytest.raises(LocalRepositoryError, match="primary key"):
        repo.upsert("auto", [{"a": 2}])


def test_primary_keys_argument_allows_upsert_on_inferred_table(tmp_path):
    repo = LocalRepository(str(tmp_path / "pk.db"), primary_keys={"auto": ["a"]})
    repo.upsert("auto", [{"a": 1, "b": 1}])
    repo.upsert("auto", [{"a": 1, "b": 2}])
    assert repo.read("auto") == [{"a": 1, "b": 2}]


def test_read_missing_table_raises(repo):
    with pytest.raises(LocalRepositoryError, match="does not exist"):
        repo.read("nope")


# Repository (generic SQLAlchemy) ----------------------------------------------
@pytest.fixture
def sql_repo(tmp_path):
    local = LocalRepository(str(tmp_path / "r.db"))
    local.create_table("t", _Schema, ["time"])
    return Repository(create_engine(f"sqlite:///{tmp_path / 'r.db'}"))


def test_repository_create_read_update_delete(sql_repo):
    sql_repo.create("t", ROWS)
    assert sql_repo.has_table("t") and len(sql_repo.read("t")) == 2
    assert sql_repo.read("t", c("Y") == 2)[0]["name"] == "b"
    sql_repo.update("t", c("Y") == 2, {"name": "z"})
    assert sql_repo.read("t", c("Y") == 2)[0]["name"] == "z"
    sql_repo.delete("t", c("Y") == 1)
    assert len(sql_repo.read("t")) == 1


@pytest.mark.xfail(strict=True, reason="GAP: Repository.read has no `columns` argument, but ETLPipeline._raw_interval "
                                       "and etl_orchestration.log_report call read(table, columns=[...])")
def test_repository_read_columns(sql_repo):
    sql_repo.create("t", ROWS)
    assert sql_repo.read("t", columns=["Y"]) == [{"Y": 1}, {"Y": 2}]


@pytest.mark.xfail(strict=True, reason="GAP: Repository.create_table is the empty IRepository stub (init_repo needs it to use PostgreSQL)")
def test_repository_create_table(tmp_path):
    repo = Repository(create_engine(f"sqlite:///{tmp_path / 'r2.db'}"))
    repo.create_table("t", _Schema, ["time"])
    assert repo.has_table("t")
