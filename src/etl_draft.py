import pandas as pd 
from pathlib import Path 
import portion as P 
from portion import Interval

import common.domain.weather as weather 
import common.domain.taxi as taxi 
import common.domain.holiday as holiday 

import etl.app.quarantine as quarantine 
import etl.app.report as report
from etl.app.pipeline import ETLConfig, ETLPipeline 

from init_db import init_repo, reset_db


DB_PATH = Path(__file__).parent.parent / "data" / "local.db"   # tp/data/local.db 


def etl_orchestration(interval:Interval): 
    repo_config = [ 
        (weather.RAW_TABLE, weather.WeatherRawSchema, [weather.TIME_FIELD]), 
        (weather.CURATED_TABLE, weather.WeatherCuratedSchema, [weather.TIME_FIELD]), 
        (taxi.RAW_TABLE, taxi.TaxiRawSchema, [taxi.TIME_FIELD]), 
        (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, [taxi.TIME_FIELD]), 
        (holiday.RAW_TABLE, holiday.HolidayRawSchema, [holiday.TIME_FIELD]), 
        (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, [holiday.TIME_FIELD]), 
        (quarantine.QUARANTINE_TABLE, quarantine.QuarantineSchema, [quarantine.QUARANTINE_PK]), 
        (report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK]), 
    ] 

    # Creates .db and its tables if they don't already exists, but does not override existing data. 
    repo = init_repo(DB_PATH, repo_config) 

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

    # runs an etl pipeline, 1 for each source of data. 
    configs = [weather_config, taxi_config, holiday_config]
    for config in configs: 
        etl = ETLPipeline(config) 
        print(f"\n == Pipeline: {config.pipeline_name} == ") 
        rp = etl.run(interval) 
        print(f"Report:\n{rp}") 



a = "2025-04-01"
b = "2026-08-05"

interval = P.closed( 
    pd.Timestamp(a), 
    pd.Timestamp(b), 
) 

reset_db(DB_PATH) 
etl_orchestration(interval)

