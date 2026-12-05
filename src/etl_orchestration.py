
# python src/etl_orchestration.py --start 2024-01-01 --end 2026-12-04 

import sys 
import pandas as pd 
from datetime import datetime 
from pathlib import Path 
from dataclasses import dataclass, field, asdict 
import portion as P 
from portion import Interval 
import tyro 

from domain.sources import TAXI_SOURCE, WEATHER_SOURCE, HOLIDAY_SOURCE 
import etl.quarantine as quarantine 
import etl.report as report 
from etl.pipeline import ETLConfig, ETLPipeline 
from init_db import init_repo, reset_db, DEFAULT_DB 



TABLES = [      # (table, schema, primary key): the create_table calls of the draft
    (WEATHER_SOURCE.raw_table, WEATHER_SOURCE.raw_schema, [WEATHER_SOURCE.time_field]),
    (WEATHER_SOURCE.curated_table, WEATHER_SOURCE.curated_schema, [WEATHER_SOURCE.time_field]),
    (TAXI_SOURCE.raw_table, TAXI_SOURCE.raw_schema, [TAXI_SOURCE.time_field]),
    (TAXI_SOURCE.curated_table, TAXI_SOURCE.curated_schema, [TAXI_SOURCE.time_field]),
    (HOLIDAY_SOURCE.raw_table, HOLIDAY_SOURCE.raw_schema, [HOLIDAY_SOURCE.time_field]),
    (HOLIDAY_SOURCE.curated_table, HOLIDAY_SOURCE.curated_schema, [HOLIDAY_SOURCE.time_field]),
    (quarantine.QUARANTINE_TABLE, quarantine.QuarantineSchema, [quarantine.QUARANTINE_PK]),
    (report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK]),
]

COMMON_CONFIGS = { 
    'quarantine_table':quarantine.QUARANTINE_TABLE, 
    'report_table':report.REPORT_TABLE, 
}
ETL_CONFIGS = {
    "taxi": {'pipeline_name':'taxi_pipeline', **asdict(TAXI_SOURCE), **COMMON_CONFIGS}, 
    "weather": {'pipeline_name':'weather_pipeline', **asdict(WEATHER_SOURCE), **COMMON_CONFIGS}, 
    "holiday": {'pipeline_name':'holiday_pipeline', **asdict(HOLIDAY_SOURCE), **COMMON_CONFIGS}
}
SOURCES = ["weather", "taxi", "holiday"] 
TODAY = pd.Timestamp.today().normalize() 
BEGINNING = pd.Timestamp("2024-01-01").normalize() 

@dataclass 
class ETLCliDto: 
    sources: list[str] = field(default_factory=lambda: list(SOURCES)) 
    start:datetime = field(default=BEGINNING) 
    end:datetime = field(default=TODAY) 
    reset: bool = False 
    refresh_raw: bool = False 
    db: Path = DEFAULT_DB                                   # from common.cli

    def make_interval(self) -> Interval: 
        return P.closed(self.start, self.end) 


def main(argv: list[str] | None = None) -> int: 
    args = tyro.cli(ETLCliDto) 
    interval = args.make_interval() 

    if args.reset:
        reset_db(args.db)
    args.db.parent.mkdir(parents=True, exist_ok=True)

    repo = init_repo(args.db, TABLES) 
    #configs = make_configs(repo) 

    n_fails = 0
    for s in args.sources:
        config = ETLConfig(**ETL_CONFIGS[s], repo=repo) 
        result = ETLPipeline(config).run(interval, refresh_raw=args.refresh_raw) 
        print(result)
        n_fails += result.error is not None
    return 1 if n_fails else 0 



if __name__ == "__main__":
    sys.exit(main())
