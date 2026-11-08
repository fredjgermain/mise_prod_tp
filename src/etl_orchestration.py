import argparse
import sys

from datetime import datetime
from pathlib import Path 
from dataclasses import dataclass, field, asdict
import portion as P
from portion import Interval

import common.domain.configs as domain_config
import etl.app.quarantine as quarantine
import etl.app.report as report

from common.app.ports import IRepository 
from common.cli import add_db_arg, add_interval_args, interval_from_args, DEFAULT_DB 
from etl.app.pipeline import ETLConfig, ETLPipeline 
from init_db import init_repo, reset_db 
import tyro 


WEATHER = domain_config.WEATHER_CONFIG 
TAXI = domain_config.TAXI_CONFIG 
HOLIDAY = domain_config.HOLIDAY_CONFIG 


TABLES = [      # (table, schema, primary key): the create_table calls of the draft
    (WEATHER.raw_table, WEATHER.raw_schema, [WEATHER.time_field]),
    (WEATHER.curated_table, WEATHER.curated_schema, [WEATHER.time_field]),
    (TAXI.raw_table, TAXI.raw_schema, [TAXI.time_field]),
    (TAXI.curated_table, TAXI.curated_schema, [TAXI.time_field]),
    (HOLIDAY.raw_table, HOLIDAY.raw_schema, [HOLIDAY.time_field]),
    (HOLIDAY.curated_table, HOLIDAY.curated_schema, [HOLIDAY.time_field]),
    (quarantine.QUARANTINE_TABLE, quarantine.QuarantineSchema, [quarantine.QUARANTINE_PK]),
    (report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK]),
]


def make_configs(repo: IRepository) -> dict[str, ETLConfig]:
    common_config = {
        'quarantine_table':quarantine.QUARANTINE_TABLE, 
        'report_table':report.REPORT_TABLE, 
        'repo':repo, 
    }

    return {
        "weather": ETLConfig(**asdict(WEATHER), **common_config), 
        "taxi": ETLConfig( **asdict(TAXI), **common_config), 
        "holiday": ETLConfig( **asdict(HOLIDAY), **common_config)
    }

SOURCES = ["weather", "taxi", "holiday"] 


@dataclass 
class ETLCliDto: 
    sources: list[str] = field(default_factory=lambda: list(SOURCES)) 
    start:datetime | None = None
    end:datetime | None = None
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
    configs = make_configs(repo) 

    n_fails = 0
    for s in args.sources:
        result = ETLPipeline(configs[s]).run(interval, refresh_raw=args.refresh_raw) 
        print(result)
        n_fails += result.error is not None
    return 1 if n_fails else 0 



if __name__ == "__main__":
    sys.exit(main())
