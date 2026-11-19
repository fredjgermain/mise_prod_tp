
# python src/etl_orchestration.py --start 2024-01-01 --end 2026-10-01

import sys 
import pandas as pd
from datetime import datetime 
from pathlib import Path 
from dataclasses import dataclass, field, asdict 
import portion as P 
from portion import Interval 
import tyro 

import common.domain.configs as domain_config 
from common.app.ports import IRepository 
import etl.quarantine as quarantine 
import etl.report as report 
from etl.pipeline import ETLConfig, ETLPipeline 
from init_db import init_repo, reset_db, DEFAULT_DB 


#WEATHER = domain_config.WEATHER_CONFIG 
TAXI = domain_config.TAXI_CONFIG 
#HOLIDAY = domain_config.HOLIDAY_CONFIG 

TABLES = [      # (table, schema, primary key): the create_table calls of the draft
    (TAXI.raw_table, TAXI.raw_schema, [TAXI.time_field]),
    (TAXI.curated_table, TAXI.curated_schema, [TAXI.time_field]),
    (quarantine.QUARANTINE_TABLE, quarantine.QuarantineSchema, [quarantine.QUARANTINE_PK]),
    (report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK]),
]


repo = init_repo(DEFAULT_DB, TABLES) 

common_config = {
    'quarantine_table':quarantine.QUARANTINE_TABLE, 
    'report_table':report.REPORT_TABLE, 
    'repo':repo, 
}


a, b = pd.Timestamp('2024-01-01'), pd.Timestamp('2026-10-01') 
interval = P.closed(a, b) 


config = ETLConfig(**asdict(TAXI), **common_config) 
etl = ETLPipeline(config) 
etl._init_context(interval) 

table, time_field, interval = etl.config.raw_table, etl.config.time_field, etl.context.interval
rows = etl.config.repo.read(table, columns=[time_field]) if etl.config.repo.has_table(table) else []
if rows:
    raw_time = [pd.Timestamp(r[time_field]) for r in rows]
    raw_interval = P.closed(min(raw_time), max(raw_time))
else:
    raw_interval = P.empty()

missing_interval = interval - raw_interval 
print(raw_interval, missing_interval) 

ext = etl.config.fetcher(missing_interval) 
print(ext) 
#etl.config.repo.upsert(etl.config.raw_table, to_records(ext)) 





# MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.joblib"

# TARGET_SOURCE = (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi.taxi_transformer, taxi.taxi_features, taxi.taxi_future)
# EXOG_SOURCES = [
#     (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_transformer, weather.weather_features, weather.weather_future),
#     (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday.holiday_transformer, holiday.holiday_features, holiday.holiday_future),
# ]

# DATE = 'date'

# repo = LocalRepository(str(DEFAULT_DB)) 

# # get curated data. 
# for table, schema, trf, feat, futu in [TARGET_SOURCE, *EXOG_SOURCES]: 
#     df = pd.DataFrame(repo.read(table)) 
#     df[DATE] = pd.to_datetime(df[DATE]) 
#     df = df.sort_values(DATE).reset_index(drop=True)      # SQL cannot guarantee sorting 
#     print(df) 

# weather and holiday can be featured once, then selectively merge with target_source. 
# 





# load archived, keep each separate? 


