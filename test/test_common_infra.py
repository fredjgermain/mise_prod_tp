'''common/infra/local_repository.py: the SQLite adapter, on a temporary database.'''
from datetime import date, datetime

import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.typing import Series
from sqlalchemy import Boolean, Date, DateTime, Float, Integer, String
from sqlalchemy import column as c

from common.infra.local_repository import LocalRepository, LocalRepositoryError, _sql_type


class _Schema(pa.DataFrameModel):
    date: Series[pa.DateTime] = pa.Field(unique=True)
    value: Series[float]
    count: Series[int]
    flag: Series[bool]
    name: Series[str]


ROWS = [
    {"date": datetime(2026, 1, 1), "value": 1.5, "count": 1, "flag": True, "name": "a"},
    {"date": datetime(2026, 1, 2), "value": 2.5, "count": 2, "flag": False, "name": "b"},
    {"date": datetime(2026, 1, 3), "value": 3.5, "count": 3, "flag": True, "name": "c"},
]


@pytest.fixture
def table(repo):
    repo.create_table("t", _Schema, ["date"])
    repo.upsert("t", ROWS)
    return repo


@pytest.mark.parametrize("value, expected", [
    (True, Boolean), (3, Integer), (1.5, Float), (datetime(2026, 1, 1), DateTime),
    (date(2026, 1, 1), Date), ("x", String), (None, String),
])
def test_sql_type(value, expected):
    assert _sql_type(value) is expected


def test_create_table_from_schema(repo):
    assert not repo.has_table("t")
    repo.create_table("t", _Schema, ["date"])
    assert repo.has_table("t")
    t = repo._table("t")
    assert [col.name for col in t.primary_key] == ["date"]
    assert isinstance(t.c["date"].type, DateTime)
    assert isinstance(t.c["value"].type, Float)
    assert isinstance(t.c["count"].type, Integer)
    assert isinstance(t.c["flag"].type, Boolean)


def test_create_table_is_idempotent(repo):
    repo.create_table("t", _Schema, ["date"])
    repo.create_table("t", _Schema, ["date"])          # no error the second time
    assert repo.has_table("t")


def test_read_returns_rows_with_types(table):
    rows = table.read("t")
    assert len(rows) == 3
    assert rows[0]["date"] == datetime(2026, 1, 1)
    assert rows[0]["flag"] is True
    assert rows[0]["count"] == 1


def test_read_keys_are_plain_str(table):
    '''Regression: SQLAlchemy returns quoted_name keys, which sklearn rejects as column names.'''
    rows = table.read("t")
    assert all(type(k) is str for k in rows[0])
    df = pd.DataFrame(rows)
    assert all(type(k) is str for k in df.columns)


def test_read_with_filter_and_columns(table):
    rows = table.read("t", c("count") >= 2, columns=["date", "count"])
    assert [r["count"] for r in rows] == [2, 3]
    assert set(rows[0]) == {"date", "count"}


def test_read_missing_table_raises(repo):
    with pytest.raises(LocalRepositoryError):
        repo.read("missing")


def test_create_inserts_and_returns(repo):
    repo.create_table("t", _Schema, ["date"])
    created = repo.create("t", ROWS[:2])
    assert len(created) == 2
    assert len(repo.read("t")) == 2


def test_create_empty_is_noop(repo):
    assert repo.create("t", []) == []
    assert not repo.has_table("t")


def test_upsert_inserts_then_updates(table):
    table.upsert("t", [{**ROWS[0], "value": 10.0}, {**ROWS[2], "date": datetime(2026, 1, 4)}])
    rows = {r["date"]: r for r in table.read("t")}
    assert len(rows) == 4                               # one updated, one inserted
    assert rows[datetime(2026, 1, 1)]["value"] == 10.0


def test_upsert_empty_is_noop(table):
    assert table.upsert("t", []) == []
    assert len(table.read("t")) == 3


def test_upsert_without_primary_key_raises(repo):
    repo.create("nopk", [{"a": 1}])                     # created from data, no primary key
    with pytest.raises(LocalRepositoryError):
        repo.upsert("nopk", [{"a": 2}])


def test_table_created_from_data_uses_primary_keys(tmp_path):
    repo = LocalRepository(str(tmp_path / "pk.db"), primary_keys={"auto": ["id"]})
    repo.upsert("auto", [{"id": 1, "x": 1.0}])
    repo.upsert("auto", [{"id": 1, "x": 2.0}])
    assert repo.read("auto") == [{"id": 1, "x": 2.0}]


def test_update(table):
    updated = table.update("t", c("name") == "b", {"value": 0.0})
    assert len(updated) == 1
    assert {r["name"]: r["value"] for r in table.read("t")}["b"] == 0.0


def test_delete_with_filter(table):
    deleted = table.delete("t", c("flag") == True)      # noqa: E712 (SQL expression)
    assert len(deleted) == 2
    assert [r["name"] for r in table.read("t")] == ["b"]


def test_delete_all(table):
    table.delete("t")
    assert table.read("t") == []
