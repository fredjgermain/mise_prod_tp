import pandas as pd 
from common.ports import IRepository 
from common.utils import schema_validations, cut_interval 
from portion import Interval 

from pathlib import Path 

from infra.local_repository import LocalRepository 
from common.source import SourceConfig 



class Ingestor: 
    def __init__(self, db: Path, source:SourceConfig): 
        self.repo:IRepository = LocalRepository(str(db)) 
        self.source:SourceConfig = source 

    def ingest_raw(self) -> pd.DataFrame: 
        return self._ingest_table(self.source.raw_table) 
    
    def ingest_curated(self) -> pd.DataFrame: 
        return self._ingest_table(self.source.curated_table) 


    def fetch_historic(self, interval:Interval) -> pd.DataFrame:
        'Returns fetched, untransformed and unvalidated historical values.' 
        featch, time_field = self.source.fetcher, self.source.time_field 

        df = featch(interval).sort_values(time_field).reset_index(drop=True) 
        return df 


    def fetch_future(self, interval:Interval) -> pd.DataFrame: 
        'Returns fetched, transformed and validated future values'
        future, time_field, transformer = self.source.future_fetcher, self.source.time_field, self.source.transformer 

        df = future(interval).sort_values(time_field).reset_index(drop=True) 
        df = transformer(df, interval) 
        self._validate(df, f'future over {interval}') 
        return df 


    def ingest(self, interval: Interval) -> pd.DataFrame: 
        'Ingest values from curated and/or future over an interval' 
        time_field, time_delta = self.source.time_field, self.source.time_delta 
        df = self.ingest_curated() 
        stored_last = df[time_field].max() if not df.empty else pd.Timestamp(interval.lower) - pd.Timedelta(time_delta) 
        past, future = cut_interval(interval, stored_last, time_delta) 

        parts = [] 
        if not past.empty: 
            parts.append(df[df[time_field].apply(lambda t: t in past)]) 
        if not future.empty:                       # weather_future returns a frame without columns for an empty interval
            parts.append(self.fetch_future(future)) 
        result = pd.concat(parts, ignore_index=True) 
        self._validate(result, f"{self.source.curated_table} over {interval}")     # stored + future: no gap, no overlap
        return result


    # private methods ---------------------
    def _ingest_table(self, table:str) -> pd.DataFrame: 
        'read data from repo at table and validate from schema' 
        time_field = self.source.time_field 

        df = pd.DataFrame(self.repo.read(table)) 
        if df.empty:
            return df
        df = df.sort_values(time_field).reset_index(drop=True) # SQL cannot guarantee sorting 
        self._validate(df, table) 
        return df 


    def _validate(self, df:pd.DataFrame, what: str) -> None: 
        invalids = schema_validations(df, self.source.raw_schema) 
        if not invalids.empty:
            raise ValueError(f"Ingestion of {what}: validation failed ({len(invalids)} failure(s))")

