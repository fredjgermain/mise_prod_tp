import pandas as pd 
from dataclasses import dataclass 
from datetime import date 
import tyro

import portion as P 
from portion import Interval 

import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holi
from common.utils import schema_validations 
from init_db import DEFAULT_DB 
from common.infra.local_repository import LocalRepository 

from forecasting.pipeline import Forecaster, ForecastConfig 


a = "2026-09-30" 
b = "2026-10-10" 

interval = P.closed( 
    pd.Timestamp(a), 
    pd.Timestamp(b), 
) 

SOURCES = [
    (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi.taxi_transformer, taxi.taxi_features, taxi.taxi_future), 
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_transformer, weather.weather_features, weather.weather_future), 
    (holi.CURATED_TABLE, holi.HolidayCuratedSchema, holi.holiday_transformer, holi.holiday_features, holi.holiday_future), 
] 


repo = LocalRepository(str(DEFAULT_DB)) 
config = ForecastConfig(start=a, end=b, time_field='time', target='Y', repo=repo, sources=SOURCES) 
forecaster =  Forecaster(config) 


dfs = {} 
for table, schema, trf, feat, fut in SOURCES: 
    df_archived = pd.DataFrame(repo.read(table)) 
    df_archived = df_archived.sort_values("date").reset_index(drop=True) # SQL cannot guarantee sorting 

    df_future = trf(fut(interval)) 
    invalids = schema_validations(df_future, schema) 
    if not invalids.empty: 
        raise ValueError(f"pre-forecasting validation failed ({len(invalids)} failure(s))") 
    
    futures = feat(df_future) if futures.empty else pd.merge(futures, feat(df_future), on="date", how="left") 




# load archived, keep each separate? 


