import os
from pathlib import Path

from common.ports import IRepository
from infra.factory import make_repository

DEFAULT_DB = Path(__file__).parent.parent / "data" / "local.db"     # tp/data/local.db


def reset_db(db_path: Path):
    if os.getenv("DATABASE_URL"):
        raise ValueError("--reset only deletes the local SQLite file: unset DATABASE_URL, or drop the tables on the server")
    db_path.unlink(missing_ok=True)


def init_repo(db_path: Path, tables_conf: list = []) -> IRepository:
    repo = make_repository(db_path)
    for table, schema, pk in tables_conf:
        repo.create_table(table, schema, pk)        # primary key could be composed of several columns
    return repo