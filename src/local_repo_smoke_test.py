# Informal smoke test for LocalRepository: builds data/local.db -> raw_weather
from datetime import datetime
from pathlib import Path

import pandas as pd
import portion as P
from sqlalchemy import column as c

from src.common.domain.weather import weather_fetcher
from src.common.infra.local_repository import LocalRepository, LocalRepositoryError


DB_PATH = Path(__file__).parent.parent / "data" / "local.db"   # tp/data/local.db
TABLE = "raw_weather"


def fetch(a: str, b: str) -> list[dict]:
    df = weather_fetcher(P.closed(pd.Timestamp(a), pd.Timestamp(b)))
    return df.to_dict("records")   # IRepository speaks list[dict]

def check(label: str, cond: bool):
    print(f"[{'OK' if cond else 'FAIL'}] {label}")

def count(repo) -> int:
    return len(repo.read(TABLE))


# 0. fresh start, so the counts below are deterministic
DB_PATH.unlink(missing_ok=True)
repo = LocalRepository(str(DB_PATH), primary_keys={TABLE: ["date"]})

# 1. first upsert creates the table (columns inferred, pk = date)
first = fetch("2026-04-01", "2026-04-05")
rows = repo.upsert(TABLE, first)
check(f"first upsert returns {len(first)} rows", len(rows) == len(first))
check("table holds 5 rows", count(repo) == 5)
print(rows[0])

# 2. same data again: idempotent, no duplicates
repo.upsert(TABLE, first)
check("re-upsert keeps 5 rows", count(repo) == 5)

# 3. overlapping interval: 04-03..04-05 overwritten, 04-06..04-08 added
repo.upsert(TABLE, fetch("2026-04-03", "2026-04-08"))
check("overlap upsert gives 8 rows", count(repo) == 8)

# 4. filtered reads (use python datetime, not pd.Timestamp, in filters)
some = repo.read(TABLE, c("date").between(datetime(2026, 4, 2), datetime(2026, 4, 4)))
check("between 04-02 and 04-04 -> 3 rows", len(some) == 3)
warm = repo.read(TABLE, c("tmax") > 10)
print(f"days with tmax > 10: {[r['date'].date() for r in warm]}")

# 5. update one row, then upsert repairs it
day1 = c("date") == datetime(2026, 4, 1)
repo.update(TABLE, day1, {"tmax": 99.0})
check("update applied", repo.read(TABLE, day1)[0]["tmax"] == 99.0)
repo.upsert(TABLE, first)
check("upsert restored original tmax", repo.read(TABLE, day1)[0]["tmax"] == first[0]["tmax"])

# 6. delete one row, then upsert restores it
deleted = repo.delete(TABLE, day1)
check("delete returns 1 row", len(deleted) == 1)
check("table holds 7 rows", count(repo) == 7)
repo.upsert(TABLE, first)
check("upsert restored deleted row", count(repo) == 8)

# 7. a new instance on the same file reflects the existing table
repo2 = LocalRepository(str(DB_PATH))
check("new instance reads 8 rows", len(repo2.read(TABLE)) == 8)

# 8. expected errors
try:
    repo.read("missing_table")
    check("read on missing table raises", False)
except LocalRepositoryError as e:
    check(f"read on missing table raises ({e})", True)

try:
    repo2.upsert("no_pk_table", first)   # repo2 has no primary_keys -> table created without pk
    check("upsert without pk raises", False)
except LocalRepositoryError as e:
    check(f"upsert without pk raises ({e})", True)

print(f"\nDone. {DB_PATH} -> {TABLE}: {count(repo)} rows")