import argparse
import sys

import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday
import etl.app.quarantine as quarantine
import etl.app.report as report

from common.app.ports import IRepository
from common.cli import add_db_arg, add_interval_args, interval_from_args
from etl.app.pipeline import ETLConfig, ETLPipeline
from init_db import init_repo, reset_db


TABLES = [      # (table, schema, primary key): the create_table calls of the draft
    (weather.RAW_TABLE, weather.WeatherRawSchema, [weather.TIME_FIELD]),
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, [weather.TIME_FIELD]),
    (taxi.RAW_TABLE, taxi.TaxiRawSchema, [taxi.TIME_FIELD]),
    (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, [taxi.TIME_FIELD]),
    (holiday.RAW_TABLE, holiday.HolidayRawSchema, [holiday.TIME_FIELD]),
    (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, [holiday.TIME_FIELD]),
    (quarantine.QUARANTINE_TABLE, quarantine.QuarantineSchema, [quarantine.QUARANTINE_PK]),
    (report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK]),
]


def make_configs(repo: IRepository) -> dict[str, ETLConfig]:
    weather_config = ETLConfig( 
        pipeline_name=weather.PIPELINE_NAME, 
        time_field=weather.TIME_FIELD, 
        time_delta=weather.TIME_DELTA, 
        raw_table=weather.RAW_TABLE, 
        raw_schema=weather.WeatherRawSchema, 
        curated_table=weather.CURATED_TABLE, 
        curated_schema=weather.WeatherCuratedSchema, 
        quarantine_table=quarantine.QUARANTINE_TABLE, 
        report_table=report.REPORT_TABLE, 
        repo=repo, 
        fetcher=weather.weather_fetcher, 
        transformer=weather.weather_transformer, 
        ) 

    taxi_config = ETLConfig( 
        pipeline_name=taxi.PIPELINE_NAME, 
        time_field=taxi.TIME_FIELD, 
        time_delta=taxi.TIME_DELTA, 
        raw_table=taxi.RAW_TABLE, 
        raw_schema=taxi.TaxiRawSchema, 
        curated_table=taxi.CURATED_TABLE, 
        curated_schema=taxi.TaxiCuratedSchema, 
        quarantine_table=quarantine.QUARANTINE_TABLE, 
        report_table=report.REPORT_TABLE, 
        repo=repo, 
        fetcher=taxi.taxi_fetcher, 
        transformer=taxi.taxi_transformer, 
        )

    holiday_config = ETLConfig(
        pipeline_name=holiday.PIPELINE_NAME, 
        time_field=holiday.TIME_FIELD, 
        time_delta=holiday.TIME_DELTA, 
        raw_table=holiday.RAW_TABLE, 
        raw_schema=holiday.HolidayRawSchema, 
        curated_table=holiday.CURATED_TABLE, 
        curated_schema=holiday.HolidayCuratedSchema, 
        quarantine_table=quarantine.QUARANTINE_TABLE, 
        report_table=report.REPORT_TABLE, 
        repo=repo, 
        fetcher=holiday.holiday_fetcher, 
        transformer=holiday.holiday_transformer, 
    )

    return {"weather": weather_config, "taxi": taxi_config, "holiday": holiday_config}


SOURCES = ["weather", "taxi", "holiday"]

def parse_args(argv: list[str] | None = None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description="Run the ETL pipelines over a time interval.")
    add_interval_args(parser)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES,
                        help="pipelines to run, in this order (default: all)")
    parser.add_argument("--reset", action="store_true",
                        help="delete the database first: every table, quarantine and reports included")
    parser.add_argument("--refresh-raw", action="store_true",
                        help="refreshes and override raw datasets.")
    add_db_arg(parser) 
    return parser, parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parser, args = parse_args(argv)
    interval = interval_from_args(parser, args)

    if args.reset: 
        reset_db(args.db) # reset db if cli options requires it. 
    args.db.parent.mkdir(parents=True, exist_ok=True) 

    repo = init_repo(args.db, TABLES) 
    configs = make_configs(repo) 

    n_failed = 0 
    for name in args.sources: 
        result = ETLPipeline(configs[name]).run(interval, refresh_raw=args.refresh_raw) 
        print(result) 
        n_failed += result.error is not None 
    return 1 if n_failed else 0 


if __name__ == "__main__":
    sys.exit(main())
