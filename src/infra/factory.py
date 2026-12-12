import os
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, make_url

from common.ports import IRepository
from infra.local_repository import LocalRepository
from infra.repository import Repository


@lru_cache                                           # one engine (connection pool) per URL, shared by every call
def _engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True)    # pre_ping: reconnect if Azure closed an idle connection


def make_repository(db: Path | str) -> IRepository:
    '''PostgreSQL when DATABASE_URL is set (Azure), otherwise the SQLite file `db` (local, as today).'''
    url = os.getenv("DATABASE_URL")
    return Repository(_engine(url)) if url else LocalRepository(str(db))


def describe_db(db: Path | str) -> str:
    '''Where the data is, without the password (for MLflow and logs).'''
    url = os.getenv("DATABASE_URL")
    return make_url(url).render_as_string(hide_password=True) if url else Path(db).resolve().as_uri()