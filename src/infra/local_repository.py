
# Local SQLite adapter for IRepository made with Claude
from datetime import date, datetime
from numbers import Integral, Real

from ..common.ports import IRepository, IRepositoryError, Filter
import pandera.pandas as pa 

from sqlalchemy import (Boolean, Column, Date, DateTime, Float, Integer, MetaData, String, Table,
                        create_engine, delete, insert, inspect, select, update)
from sqlalchemy.dialects.sqlite import insert as upsert_insert



class LocalRepositoryError(IRepositoryError):
    pass



def _sql_type(value):
    # bool before Integral (bool is an int), datetime before date (datetime is a date)
    if isinstance(value, bool): return Boolean
    if isinstance(value, Integral): return Integer
    if isinstance(value, Real): return Float
    if isinstance(value, datetime): return DateTime
    if isinstance(value, date): return Date
    return String


_SQL_TYPES = {"bool": Boolean, "int64": Integer, "float64": Float, "datetime64[ns]": DateTime}



class LocalRepository(IRepository):
    '''
    IRepository backed by a local SQLite file.
    Missing tables are created on first create/upsert, columns inferred from the data.
    primary_keys: {table: [pk columns]}, required for upsert on tables created here.
    '''

    def __init__(self, path: str = "local.db", primary_keys: dict[str, list[str]] | None = None):
        self.engine = create_engine(f"sqlite:///{path}")
        self.meta = MetaData()
        self.primary_keys = primary_keys or {}

    def _table(self, name: str, data: list[dict] | None = None) -> Table:
        if name in self.meta.tables or inspect(self.engine).has_table(name):
            return Table(name, self.meta, autoload_with=self.engine)  # reflected once, then cached
        if not data:
            raise LocalRepositoryError(f"Table '{name}' does not exist")

        pk = self.primary_keys.get(name, [])
        columns = [
            Column(k, _sql_type(next((r[k] for r in data if r.get(k) is not None), None)), primary_key=k in pk)
            for k in data[0]
        ]
        t = Table(name, self.meta, *columns)
        t.create(self.engine)
        return t

    def _run(self, stmt, params=None) -> list[dict]:
        with self.engine.begin() as conn:
            # str(k): SQLAlchemy returns quoted_name keys, which sklearn doesn't accept as column names
            return [{str(k): v for k, v in r.items()} for r in conn.execute(stmt, params or {}).mappings()]

    # def _run(self, stmt, params=None) -> list[dict]:
    #     with self.engine.begin() as conn:
    #         return [dict(r) for r in conn.execute(stmt, params or {}).mappings()]


    # Public methods ------------------------------------------
    def has_table(self, table):
        return inspect(self.engine).has_table(table) 

    def create_table(self, table: str, schema: type[pa.DataFrameModel], primary_key: list[str]) -> None:
        '''Create a table from a schema'''
        if self.has_table(table):
            return
        columns = [
            Column(name, _SQL_TYPES.get(str(col.dtype), String), primary_key=name in primary_key)
            for name, col in schema.to_schema().columns.items()
        ]
        Table(table, self.meta, *columns).create(self.engine)

    def create(self, table: str, data: list[dict]) -> list[dict]:
        if not data:
            return []
        t = self._table(table, data)
        return self._run(insert(t).returning(t), data)

    def read(self, table: str, filter: Filter | None = None, columns: list[str] | None = None) -> list[dict]:
        t = self._table(table)
        stmt = select(*(t.c[k] for k in columns)) if columns else select(t)
        return self._run(stmt if filter is None else stmt.where(filter))

    # def read(self, table: str, filter: Filter | None = None) -> list[dict]:
    #     stmt = select(self._table(table))
    #     return self._run(stmt if filter is None else stmt.where(filter))

    def update(self, table: str, filter: Filter, data: dict) -> list[dict]:
        t = self._table(table)
        return self._run(update(t).where(filter).values(**data).returning(t))

    def upsert(self, table: str, data: list[dict]) -> list[dict]:
        if not data:
            return []
        t = self._table(table, data)
        pk = [c.name for c in t.primary_key]
        if not pk:
            raise LocalRepositoryError(f"Table '{table}' has no primary key, cannot upsert")
        stmt = upsert_insert(t)
        stmt = stmt.on_conflict_do_update(
            index_elements=pk,
            set_={k: stmt.excluded[k] for k in data[0] if k not in pk},
        ).returning(t)
        return self._run(stmt, data)

    def delete(self, table: str, filter: Filter | None = None) -> list[dict]:
        t = self._table(table)
        stmt = delete(t).returning(t)
        return self._run(stmt if filter is None else stmt.where(filter))


"""
from sqlalchemy import column as c

repo = LocalRepository("data/local.db", primary_keys={"raw_weather": ["date"]})
repo.upsert("raw_weather", df.to_dict("records"))
repo.read("raw_weather", c("tmax") > 20)
"""
