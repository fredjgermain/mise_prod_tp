import pandas as pd 
import pandera.pandas as pa 
import portion as P 
from portion import Interval 
from pathlib import Path 

from sqlalchemy import column as c 
from datetime import datetime 
import sqlite3, pandas as pd 

import src.domain.weather as weather
#from src.domain.taxi import taxi_fetcher, taxi_transformer, TaxiCuratedSchema 
#from src.domain.holiday import holiday_fetcher, holiday_transformer, HolidayCuratedSchema 
from src.app.pipeline import ETLConfig, ETLPipeline, to_records 
#from src.infra.repository import Repository, RepositoryError 
from src.infra.local_repository import LocalRepository 



QUARANTINED = 'quarantined' 




a = "2026-04-01"
b = "2026-08-05"

interval = P.closed( 
    pd.Timestamp(a), 
    pd.Timestamp(b), 
) 

DB_PATH = Path(__file__).parent.parent / "data" / "local.db"   # tp/data/local.db
TABLE = "raw_weather"

# 0. fresh start, so the counts below are deterministic
DB_PATH.unlink(missing_ok=True)
repo = LocalRepository(str(DB_PATH), 
    primary_keys={
        weather.RAW_TABLE: [weather.TIME_FIELD], 
        weather.CURATED_TABLE: [weather.TIME_FIELD], 

        'quarantined': 'run_id', 
        # taxi 
        # holiday 
    }) 


config = ETLConfig( 
    pipeline_name=weather.PIPELINE_NAME, 
    time_field=weather.TIME_FIELD, 
    time_delta=weather.TIME_DELTA, 
    raw_table=weather.RAW_TABLE, 
    raw_schema=weather.WeatherRawSchema, 
    curated_table=weather.CURATED_TABLE, 
    curated_schema=weather.WeatherCuratedSchema, 
    quarantine_table='quarantine_weather', 
    repo=repo, 
    fetcher=weather.weather_fetcher, 
    transformer=weather.weather_transformer, 
    )

etl = ETLPipeline(config) 

#etl.run(interval) 
etl._init_context(interval, False) 
ext = etl._extraction() 

trf = etl._transformation(ext) 

etl._loading(trf) 

etl.config.repo.upsert(etl.config.curated_table, to_records(trf)) 

print(trf) 



# table, time_field, interval = etl.config.raw_table, etl.config.time_field, etl.context.interval 

# # extraction 
# if etl.config.repo.has_table(TABLE): 
#     raw_time = pd.DataFrame(etl.config.repo.read(TABLE, columns=["date"]))['date'] 
#     raw_interval = P.closed(min(raw_time), max(raw_time)) # create raw time interval 
# else: 
#     raw_interval = interval 

# # ! min, max are not enought if there are gaps between min and max. 
# # ! how to capture all the gaps and make an intervals from them. 
# missing_interval = interval - raw_interval 
# print(missing_interval) 


# ext = etl.config.fetcher(interval) 
# etl.config.repo.upsert(etl.config.raw_table, to_records(ext)) 





# def schema_validation(data: pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame: # [index, errors]
#     '''
#     partly with Claude 

    
#     '''
#     try:
#         schema.validate(data, lazy=True)
#         return pd.DataFrame(columns=["error"])
#     except pa.errors.SchemaErrors as e:
#         cases:pd.DataFrame = e.failure_cases
#         df = cases[['index', 'column', 'check']].reset_index(drop=True)
#         df['error_type'] = pa.errors.SchemaErrors.__name__
#         #df = df.set_index("index")
#         return df










# # ETL WEATHER -------------
# def sim_weather_etl_pipeline(): 
#     raw = weather_fetcher(interval) 
#     repo.upsert(TABLE, to_records(raw)) 

#     trf = weather_transformer(raw, interval) 
#     print(trf) 

#     invalid = schema_validation(trf, WeatherCuratedSchema) 
#     print(invalid) 


# # ETL HOLIDAY --------------
# def sim_holiday_etl_pipeline():
#     raw = holiday_fetcher(interval)
#     print(raw)

#     trf = holiday_transformer(raw, interval)
#     print(trf)

#     invalid = schema_validation(trf, HolidayCuratedSchema) 
#     print(invalid) 


# # ETL TAXI ------------------
# def sim_taxi_etl_pipeline():
#     raw = taxi_fetcher(interval) 
#     print(raw) 

#     trf = taxi_transformer(raw, interval) 
#     print(trf)

#     invalid = schema_validation(raw, TaxiCuratedSchema) 
#     print(invalid) # SOME DISCONTINUOUS VALUES EXPECTED HERE 
#     invalid = schema_validation(trf, TaxiCuratedSchema) 
#     print(invalid)

# sim_weather_etl_pipeline()



# --------------------------------------------------------------


# print(df.shape)
# print(df2.shape)



# class DiscontinuityError(Exception):
#     pass 


# def continuity_validation(data: pd.DataFrame, time_field: str, time_delta: str) -> pd.DataFrame:
#     """
#     partly with Claude 

#     Return rows adjacent to a gap larger than `time_delta` in `time_field`.
#     """
#     times = data[time_field].sort_values()
#     gap_before = times.diff() > pd.Timedelta(time_delta)
#     gap_after = gap_before.shift(-1, fill_value=False)
#     broken = times.index[gap_before | gap_after]

#     res = pd.DataFrame([{'index':i, 'column':time_field, 'check':'Discontinuity'} for i in broken])
#     res['error_type'] = DiscontinuityError.__name__
#     return res



# # def continuity_validation(data: pd.DataFrame, time_field: str, time_delta: str) -> pd.DataFrame:
# #     """
# #     partly with Claude 

# #     Return rows adjacent to a gap larger than `time_delta` in `time_field`.
# #     """
# #     times = data[time_field].sort_values()
# #     gap_before = times.diff() > pd.Timedelta(time_delta)
# #     gap_after = gap_before.shift(-1, fill_value=False)
# #     broken = times.index[gap_before | gap_after]
# #     return pd.DataFrame(
# #         {"errors": [{time_field: "Discontinuity"} for _ in broken]},
# #         index=broken,
# #     )






# # def schema_validation(data: pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame: # [index, errors]
# #     '''
# #     partly with Claude 
# #     '''
# #     try:
# #         schema.validate(data, lazy=True)
# #         return pd.DataFrame(columns=["errors"])
# #     except pa.errors.SchemaErrors as e:
# #         cases:pd.DataFrame = e.failure_cases
# #         is_global = cases["index"].isna()

# #         print(cases)

# #         global_errors = {}
# #         for row in cases[is_global].itertuples(index=False):
# #             if row.check == "column_in_dataframe":
# #                 global_errors[row.failure_case] = "missing column"
# #             elif row.check.startswith("dtype("):
# #                 expected = row.check.removeprefix("dtype('").removesuffix("')")
# #                 global_errors[row.column] = f"wrong dtype should be {expected}"
# #             else:
# #                 global_errors[row.column] = row.check

# #         row_errors = {
# #             idx: dict(zip(g["column"], g["check"]))
# #             for idx, g in cases[~is_global].astype({"index": int}).groupby("index")
# #         }

# #         index = data.index if global_errors else list(row_errors)
# #         errors = {i: global_errors | row_errors.get(i, {}) for i in index}
# #         return pd.Series(errors, name="errors").to_frame()


# # invalid = schema_validation(df, WeatherSchema) 
# # 

# def testing_schema_validation(data:pd.DataFrame):
#     data.loc[5, 'tmin'] = -200 # insert invalid data. 
#     invalid = schema_validation(data, WeatherSchema) 
#     return invalid
#     #valid, quarantine = df.drop(index=invalid.index), df.loc[invalid.index] 
#     #valid, quarantine = data.drop(index=invalid.index), data.loc[invalid.index] 

#     # print('invalid')
#     # print(invalid) 
#     # print('valid')
#     # print(valid) 
#     # print('quarantine')
#     # print(quarantine)


# df = pd.concat([df, df2]).reset_index(drop=True) 

# #df = df.sample(frac=1).reset_index(drop=True) 

# errors = pd.concat([testing_schema_validation(df), continuity_validation(df, 'date', '1D')] )
# print(errors)

# #results = continuity_validation(df, 'date', '1D') 
# #print(results)
