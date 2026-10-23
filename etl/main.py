import pandas as pd 
import pandera.pandas as pa 
import portion as P 
from portion import Interval 
from pathlib import Path 

from sqlalchemy import column as c 
from datetime import datetime 
import sqlite3, pandas as pd 

import src.domain.weather as weather 
import src.domain.taxi as taxi 
import src.domain.holiday as holiday 

#from src.domain.taxi import taxi_fetcher, taxi_transformer, TaxiCuratedSchema 
#from src.domain.holiday import holiday_fetcher, holiday_transformer, HolidayCuratedSchema 
from src.app.pipeline import ETLConfig, ETLPipeline, to_records 
#from src.infra.repository import Repository, RepositoryError 
from src.infra.local_repository import LocalRepository 



QUARANTINE_TABLE = 'quarantined' 
QUARANTINE_PK = 'run_id'



a = "2026-04-01"
b = "2026-08-05"

interval = P.closed( 
    pd.Timestamp(a), 
    pd.Timestamp(b), 
) 

DB_PATH = Path(__file__).parent.parent / "data" / "local.db"   # tp/data/local.db
# TABLE = "raw_weather"

# 0. fresh start, so the counts below are deterministic
DB_PATH.unlink(missing_ok=True)
repo = LocalRepository(str(DB_PATH), 
    primary_keys={
        # weather 
        weather.RAW_TABLE: [weather.TIME_FIELD], 
        weather.CURATED_TABLE: [weather.TIME_FIELD], 

        # taxi 
        taxi.RAW_TABLE: [taxi.TIME_FIELD], 
        taxi.CURATED_TABLE: [taxi.TIME_FIELD], 

        # holiday 
        holiday.RAW_TABLE: [holiday.TIME_FIELD], 
        holiday.CURATED_TABLE: [holiday.TIME_FIELD], 

        # quarantine
        QUARANTINE_TABLE: [QUARANTINE_PK], 
    }) 


weather_config = ETLConfig( 
    pipeline_name=weather.PIPELINE_NAME, 
    time_field=weather.TIME_FIELD, 
    time_delta=weather.TIME_DELTA, 
    raw_table=weather.RAW_TABLE, 
    raw_schema=weather.WeatherRawSchema, 
    curated_table=weather.CURATED_TABLE, 
    curated_schema=weather.WeatherCuratedSchema, 
    quarantine_table='quarantine', 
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
    quarantine_table='quarantine', 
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
    quarantine_table='quarantine', 
    repo=repo, 
    fetcher=holiday.holiday_fetcher, 
    transformer=holiday.holiday_transformer, 
)

weather_etl = ETLPipeline(weather_config) 
weather_etl.run(interval) 

taxi_etl = ETLPipeline(taxi_config) 
taxi_etl.run(interval) 

holiday_etl = ETLPipeline(holiday_config) 
holiday_etl.run(interval) 


