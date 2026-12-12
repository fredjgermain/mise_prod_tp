'''infra/: LocalRepository (SQLite file), Repository (SQLAlchemy engine; tested on SQLite, without upsert) and the factory.'''
import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.typing import Series
from sqlalchemy import column as c
from sqlalchemy import create_engine, inspect

from infra import factory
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


def test_repository_read_columns(sql_repo):
    sql_repo.create("t", ROWS)
    assert sql_repo.read("t", columns=["Y"]) == [{"Y": 1}, {"Y": 2}]


def test_repository_create_table(tmp_path):
    repo = Repository(create_engine(f"sqlite:///{tmp_path / 'r2.db'}"))
    repo.create_table("t", _Schema, ["time"])
    repo.create_table("t", _Schema, ["time"])                       # idempotent
    cols = {col["name"]: (str(col["type"]), col["primary_key"]) for col in inspect(repo.engine).get_columns("t")}
    assert cols["time"] == ("DATETIME", 1) and cols["Y"][0] == "INTEGER" and cols["name"][0] == "VARCHAR"


def test_repository_read_returns_str_keys(sql_repo):
    sql_repo.create("t", ROWS)
    assert all(type(k) is str for k in sql_repo.read("t")[0])         # issue 7: no quoted_name keys


# factory ----------------------------------------------------------------------
@pytest.fixture
def no_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_make_repository_local_by_default(tmp_path, no_database_url):
    repo = factory.make_repository(tmp_path / "local.db")
    assert isinstance(repo, LocalRepository)
    assert str(repo.engine.url).endswith("local.db")


def test_make_repository_uses_database_url(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'remote.db').as_posix()}"           # any SQLAlchemy URL: PostgreSQL on Azure
    monkeypatch.setenv("DATABASE_URL", url)
    repo = factory.make_repository(tmp_path / "ignored.db")
    assert isinstance(repo, Repository) and str(repo.engine.url) == url
    assert factory.make_repository(tmp_path / "other.db").engine is repo.engine      # one engine per URL
    assert not (tmp_path / "ignored.db").exists()


def test_describe_db_local(tmp_path, no_database_url):
    assert factory.describe_db(tmp_path / "local.db") == (tmp_path / "local.db").resolve().as_uri()


def test_describe_db_hides_password(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:s3cret@db.example.test:5432/taxi?sslmode=require")
    described = factory.describe_db("ignored.db")
    assert "s3cret" not in described
    assert described.startswith("postgresql://user:***@db.example.test:5432/taxi")
