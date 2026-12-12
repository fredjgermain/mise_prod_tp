
# Adapter for IRepository made with Claude
from common.ports import IRepository, IRepositoryError, Filter
import pandera.pandas as pa
from sqlalchemy import (Boolean, Column, DateTime, Engine, Float, Integer, MetaData, String, Table,
                        delete, insert, select, update, inspect)
from sqlalchemy.dialects.postgresql import insert as upsert_insert

_SQL_TYPES = {"bool": Boolean, "int64": Integer, "float64": Float, "datetime64[ns]": DateTime}



class RepositoryError(IRepositoryError): 
    pass 



class Repository(IRepository):

    def __init__(self, engine: Engine):
        self.engine = engine
        self.meta = MetaData()

    def _table(self, name: str) -> Table:
        return Table(name, self.meta, autoload_with=self.engine)  # reflected once, then cached

    def _run(self, stmt, params=None) -> list[dict]:
        with self.engine.begin() as conn:
            # str(k): SQLAlchemy returns quoted_name keys, which sklearn doesn't accept as column names
            return [{str(k): v for k, v in r.items()} for r in conn.execute(stmt, params or {}).mappings()]

    def create_table(self, table: str, schema: type[pa.DataFrameModel], primary_key: list[str]) -> None:
        '''Create a table from a schema (no-op if it exists).'''
        if self.has_table(table):
            return
        columns = [
            Column(name, _SQL_TYPES.get(str(col.dtype), String), primary_key=name in primary_key)
            for name, col in schema.to_schema().columns.items()
        ]
        Table(table, self.meta, *columns).create(self.engine)


    # Public methods ------------------------------------------
    def has_table(self, table):
        return inspect(self.engine).has_table(table) 

    def create(self, table: str, data: list[dict]) -> list[dict]:
        if not data:
            return []
        t = self._table(table)
        return self._run(insert(t).returning(t), data)

    def read(self, table: str, filter: Filter | None = None, columns: list[str] | None = None) -> list[dict]:
        t = self._table(table)
        stmt = select(*(t.c[k] for k in columns)) if columns else select(t)
        return self._run(stmt if filter is None else stmt.where(filter))

    def update(self, table: str, filter: Filter, data: dict) -> list[dict]:
        t = self._table(table)
        return self._run(update(t).where(filter).values(**data).returning(t))

    def upsert(self, table: str, data: list[dict]) -> list[dict]:
        if not data:
            return []
        t = self._table(table)
        pk = [c.name for c in t.primary_key]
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

repo.read("trips", (c("zone") == 2) & (c("fare") >= 10))
repo.read("trips", c("zone").in_([1, 3]) | c("ts").between(start, end))
repo.update("trips", c("id") == 1, {"fare": 6.5})
repo.delete("trips", ~c("zone").in_([1, 3]))

# pip install "psycopg[binary]"
engine = create_engine("postgresql+psycopg://postgres.<project-ref>:<password>@<host>:5432/postgres")
repo = Repository(engine)

"""