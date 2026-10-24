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
import src.app.quarantine as quarantine 
import src.app.report as report

#from src.domain.taxi import taxi_fetcher, taxi_transformer, TaxiCuratedSchema 
#from src.domain.holiday import holiday_fetcher, holiday_transformer, HolidayCuratedSchema 
from src.app.pipeline import ETLConfig, ETLPipeline, to_records, to_quarantine 
from src.app.errors import ETLError

#from src.infra.repository import Repository, RepositoryError 
from src.infra.local_repository import LocalRepository 



a = "2025-04-01"
b = "2026-08-05"

interval = P.closed( 
    pd.Timestamp(a), 
    pd.Timestamp(b), 
) 

DB_PATH = Path(__file__).parent.parent / "data" / "local.db"   # tp/data/local.db
# TABLE = "raw_weather"

# 0. fresh start, so the counts below are deterministic
DB_PATH.unlink(missing_ok=True)
repo = LocalRepository(str(DB_PATH))

# repo = LocalRepository(str(DB_PATH), 
#     primary_keys={
#         # weather 
#         # weather.RAW_TABLE: [weather.TIME_FIELD], 
#         # weather.CURATED_TABLE: [weather.TIME_FIELD], 

#         # # taxi 
#         # taxi.RAW_TABLE: [taxi.TIME_FIELD], 
#         # taxi.CURATED_TABLE: [taxi.TIME_FIELD], 

#         # # holiday 
#         # holiday.RAW_TABLE: [holiday.TIME_FIELD], 
#         # holiday.CURATED_TABLE: [holiday.TIME_FIELD], 

#         # quarantine
#         #QUARANTINE_TABLE: [QUARANTINE_PK], 
#     }) 


# initialize each table in repository 
repo.create_table(weather.RAW_TABLE, weather.WeatherRawSchema, [weather.TIME_FIELD])
repo.create_table(weather.CURATED_TABLE, weather.WeatherCuratedSchema, [weather.TIME_FIELD])

repo.create_table(taxi.RAW_TABLE, taxi.TaxiRawSchema, [taxi.TIME_FIELD])
repo.create_table(taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, [taxi.TIME_FIELD])

repo.create_table(holiday.RAW_TABLE, holiday.HolidayRawSchema, [holiday.TIME_FIELD])
repo.create_table(holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, [holiday.TIME_FIELD]) 

repo.create_table(quarantine.QUARANTINE_TABLE, quarantine.QuarantineSchema, [quarantine.QUARANTINE_PK]) 
repo.create_table(report.REPORT_TABLE, report.ETLReportSchema, [report.REPORT_PK]) 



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

etl = ETLPipeline(weather_config) 
etl._init_context(interval, False) 

print(f"[Running - {etl.config.pipeline_name}]") 
try:
    # extraction
    ext = etl._extraction() 

    # introduce invalid data point 
    ext.loc[0, 'snow'] = -10

    print(f"[Extraction - {ext.shape}, target table {etl.config.raw_table}]") 

    # transformation 
    trf = etl._transformation(ext) 
    print(f"[Transformation - {trf.shape}]") 

    # loading 
    print(f"[Loading - target table {etl.config.curated_table}]") 
    etl._loading(trf) 
    print(f"[Complete]") 

except ETLError as e: # 
    etl.context.error = e 
    print(f"[ETL error] {e}") 
    # log( pipeline error ... ) 

rep = etl._make_report(etl.config, etl.context) 
etl._save_report(rep) 
#print(rep)



# payload = ext.loc[invalids.index].to_dict('records') 
# # ' '.join(f"{k}:{v}") for k,v in row 
# error = [ f"{row['error_type']}:{row['check']} at column {row['column']}"  for row in invalids[['error_type', 'check', 'column',]].to_dict('records') ] 
# print(error) 
# qs = pd.DataFrame({'payload':payload, 'error':error})
# qs['run_id'] = 
# print(qs)


# configs = [weather_config, taxi_config, holiday_config]
# # configs = [holiday_config] 
# for config in configs: 
#     etl = ETLPipeline(config) 
#     report = etl.run(interval) 
#     print(report)



