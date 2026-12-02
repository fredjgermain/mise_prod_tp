import joblib
import numpy as np 
import pandas as pd 
from dataclasses import dataclass 
from typing import Callable
from xgboost import XGBRegressor
import pandera.pandas as pa
from common.app.ports import IRepository 
from common.utils import schema_validations
import portion as P
from portion import Interval

import sys
from dataclasses import dataclass
from pathlib import Path

import tyro

import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday
from common.infra.local_repository import LocalRepository
from forecasting.config import ExogSource, ForecastConfig, TargetSource
from forecasting.pipeline import ForecastPipeline
from init_db import DEFAULT_DB



type Transformer = Callable[[pd.DataFrame, Interval], pd.DataFrame]     # fill gaps: one row per period
type Featurer = Callable[[pd.DataFrame], pd.DataFrame]                  # curated -> model columns
type FutureFetcher = Callable[[Interval], pd.DataFrame]                 # values (realized or forecasted) over an interval
type LagsAt = Callable[[np.ndarray, int], np.ndarray]                   # (y, i) -> lag values for position i

# make a class ingestor 

# takes source information 
# ingest (table, schema) # ingest witou


@dataclass(frozen=True)
class Source:
    '''A daily exogenous source (weather, holiday).'''
    table: str 
    time_field: str 
    time_delta: str 
    schema: type[pa.DataFrameModel]
    transformer: Transformer
    featurer: Featurer
    future: FutureFetcher


def cut_interval(interval: Interval, cut: pd.Timestamp, step: str | pd.Timedelta) -> tuple[Interval, Interval]:
    '''Split `interval` at `cut`: (part up to cut, included), (part from cut + step).'''
    left = interval & P.closed(-P.inf, cut)
    right = interval & P.closed(cut + pd.Timedelta(step), P.inf)     # '1D', '1h' or a Timedelta
    return left, right


class Ingestor: 
    def __init__(self, db: Path, source:Source): 
        self.repo:IRepository = LocalRepository(str(db)) 
        self.source:Source = source 


    def ingest_from_repo(self) -> pd.DataFrame: 
        'read data from repo at table and validate from schema' 
        table, time_field = self.source.table, self.source.time_field 

        df = pd.DataFrame(self.repo.read(table)) 
        if df.empty:
            return df
        df = df.sort_values(time_field).reset_index(drop=True) # SQL cannot guarantee sorting 
        self._validate(df, table) 
        return df 


    def ingest_future(self, interval:Interval) -> pd.DataFrame: 
        future, time_field, transformer = self.source.future, self.source.time_field, self.source.transformer 

        df = future(interval).sort_values(time_field).reset_index(drop=True) 
        df = transformer(df, interval) 
        self._validate(df, f'future over {interval}') 
        return df 


    def ingest(self, interval: Interval) -> pd.DataFrame:
        time_field, time_delta = self.source.time_field, self.source.time_delta
        df = self.ingest_from_repo()
        stored_last = df[time_field].max() if not df.empty else pd.Timestamp(interval.lower) - pd.Timedelta(time_delta)
        past, future = cut_interval(interval, stored_last, time_delta)

        parts = []
        if not past.empty:
            parts.append(df[df[time_field].apply(lambda t: t in past)])
        if not future.empty:                       # weather_future returns a frame without columns for an empty interval
            parts.append(self.ingest_future(future))
        result = pd.concat(parts, ignore_index=True)
        self._validate(result, f"{self.source.table} over {interval}")     # stored + future: no gap, no overlap
        return result


    def _validate(self, df:pd.DataFrame, what: str) -> None: 
        invalids = schema_validations(df, self.source.schema) 
        if not invalids.empty:
            raise ValueError(f"Ingestion of {what}: validation failed ({len(invalids)} failure(s))")


taxi_source:Source = Source(
    table=taxi.CURATED_TABLE, 
    time_field=taxi.TIME_FIELD, 
    time_delta=taxi.TIME_DELTA, 
    schema=taxi.TaxiCuratedSchema, 
    transformer=taxi.taxi_transformer, 
    featurer=taxi.taxi_features, 
    future=taxi.taxi_future
    )


weather_source:Source = Source(
    table=weather.CURATED_TABLE, 
    time_field=weather.TIME_FIELD, 
    time_delta=weather.TIME_DELTA, 
    schema=weather.WeatherCuratedSchema, 
    transformer=weather.weather_transformer, 
    featurer=weather.weather_features, 
    future=weather.weather_future
    )

today = pd.Timestamp.today().normalize()



# 1. stored only: no network
taxi_stored    = P.closed(pd.Timestamp("2026-09-01 00:00"), pd.Timestamp("2026-09-30 23:00"))   # 720 hours
weather_stored = P.closed(pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-30"))               # 30 days

# 2. straddles the end of the stored data: stored part + fetched part
weather_mixed  = P.closed(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-12-10"))   # 7 stored + 7 from the archive
taxi_mixed     = P.openclosed(pd.Timestamp("2026-09-30 23:00"), pd.Timestamp("2026-10-01 05:00"))   # 6 placeholders (taxi_future)


ing = Ingestor(DEFAULT_DB, weather_source) 
df = ing.ingest(weather_mixed) 

print(df) 









