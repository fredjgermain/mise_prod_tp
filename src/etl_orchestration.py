# python src/etl_orchestration.py --start 2024-01-01 --end 2026-12-04

import sys
import mlflow
import pandas as pd
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
import portion as P
from portion import Interval
import tyro

from common.tracking import ETL_EXPERIMENT, setup_mlflow
from domain.sources import TAXI_SOURCE, WEATHER_SOURCE, HOLIDAY_SOURCE
import etl.quarantine as quarantine
import etl.report as report
from etl.pipeline import ETLConfig, ETLPipeline
from etl.report import ETLReport
from init_db import init_repo, reset_db, DEFAULT_DB


TABLES = [      # (table, schema, primary key)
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
    'quarantine_table': quarantine.QUARANTINE_TABLE,
    'report_table': report.REPORT_TABLE,
}
ETL_CONFIGS = {
    "taxi": {'pipeline_name': 'taxi_pipeline', **asdict(TAXI_SOURCE), **COMMON_CONFIGS},
    "weather": {'pipeline_name': 'weather_pipeline', **asdict(WEATHER_SOURCE), **COMMON_CONFIGS},
    "holiday": {'pipeline_name': 'holiday_pipeline', **asdict(HOLIDAY_SOURCE), **COMMON_CONFIGS}
}
SOURCES = ["weather", "taxi", "holiday"]
TODAY = pd.Timestamp.today().normalize()
BEGINNING = pd.Timestamp("2024-01-01").normalize()


@dataclass
class ETLCliDto:
    sources: list[str] = field(default_factory=lambda: list(SOURCES))
    start: datetime = field(default=BEGINNING)
    end: datetime = field(default=TODAY)
    reset: bool = False
    refresh_raw: bool = False
    db: Path = DEFAULT_DB

    def make_interval(self) -> Interval:
        return P.closed(self.start, self.end)


def log_report(source: str, result: ETLReport, repo, curated_table: str, time_field: str) -> None:
    '''One nested MLflow run per source, from the ETLReport (+ the freshness of the curated table).'''
    with mlflow.start_run(run_name=source, nested=True):
        mlflow.set_tags({
            "source": source,
            "status": "failed" if result.error else "success",
            "error_type": type(result.error).__name__ if result.error else "",
            "etl_run_id": result.run_id,                    # same id as in the etl_reports table
        })
        mlflow.log_params({
            "interval": P.to_string(result.interval, conv=lambda t: pd.Timestamp(t).isoformat()),
            "raw_table": result.raw_table, "curated_table": result.curated_table,
        })
        metrics = {
            "n_fetched": result.n_fetched, "n_raw": result.n_raw,
            "n_curated": result.n_curated, "n_quarantined": result.n_quarantined,
            "duration_s": result.duration_s,
        }
        if result.n_curated:                                # completeness: rows created by the transformer
            metrics["filled_ratio"] = (result.n_curated - result.n_raw) / result.n_curated
        times = [pd.Timestamp(r[time_field]) for r in repo.read(curated_table, columns=[time_field])]
        if times:                                           # freshness: days between the last row and now
            metrics["data_age_days"] = (pd.Timestamp.now() - max(times)).total_seconds() / 86400
        mlflow.log_metrics(metrics)
        mlflow.log_text(str(result), "report.txt")


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(ETLCliDto, args=argv)
    interval = args.make_interval()

    if args.reset:
        reset_db(args.db)
    args.db.parent.mkdir(parents=True, exist_ok=True)

    repo = init_repo(args.db, TABLES)
    setup_mlflow(ETL_EXPERIMENT)

    n_fails = 0
    with mlflow.start_run(run_name=f"etl_{datetime.now():%Y%m%d_%H%M}"):
        mlflow.set_tag("stage", "etl")
        mlflow.log_params({"sources": args.sources, "start": str(args.start), "end": str(args.end),
                           "reset": args.reset, "refresh_raw": args.refresh_raw})
        for s in args.sources:
            config = ETLConfig(**ETL_CONFIGS[s], repo=repo)
            result = ETLPipeline(config).run(interval, refresh_raw=args.refresh_raw)
            print(result)
            log_report(s, result, repo, config.curated_table, config.time_field)
            n_fails += result.error is not None
        mlflow.log_metric("n_fails", n_fails)
        mlflow.set_tag("status", "failed" if n_fails else "success")
    return 1 if n_fails else 0


if __name__ == "__main__":
    sys.exit(main())
