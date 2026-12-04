import pandas as pd 
import pandera.pandas as pa
from pathlib import Path 
import portion as P
from portion import Interval 


from common.ports import IRepository 
from common.utils import schema_validations, cut_interval 
from infra.local_repository import LocalRepository 
from common.source import SourceConfig 



class Ingestor: 
    def __init__(self, db: Path, source:SourceConfig): 
        self.repo:IRepository = LocalRepository(str(db)) 
        self.source:SourceConfig = source 

    def ingest_raw(self) -> tuple[pd.DataFrame, Interval]:
        table, schema = self.source.raw_table, self.source.raw_schema
        df, interval = self._ingest_table(table) 
        self._validate(schema, df, f"{table}")     # stored + future: no gap, no overlap
        return df, interval
    
    def ingest_curated(self) -> tuple[pd.DataFrame, Interval]:
        table, schema = self.source.curated_table, self.source.curated_schema
        df, interval = self._ingest_table(table) 
        self._validate(schema, df, f"{table}")     # stored + future: no gap, no overlap
        return df, interval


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
        return df 


    def ingest(self, interval: Interval, block_future:bool=False) -> pd.DataFrame: 
        'Ingest values from curated and/or future over an interval' 
        time_field, time_delta, schema = self.source.time_field, self.source.time_delta, self.source.curated_schema 
        df, _ = self.ingest_curated() 
        stored_last = df[time_field].max() if not df.empty else pd.Timestamp(interval.lower) - pd.Timedelta(time_delta) 
        past, future = cut_interval(interval, stored_last, time_delta) 

        parts = [] 
        if not past.empty: 
            parts.append(df[df[time_field].apply(lambda t: t in past)]) 
        if not future.empty and not block_future:                       # weather_future returns a frame without columns for an empty interval
            parts.append(self.fetch_future(future)) 
        result = pd.concat(parts, ignore_index=True) 
        self._validate(schema, result, f"{self.source.curated_table} over {interval}")     # stored + future: no gap, no overlap
        return result


    def _ingest_table(self, table: str) -> tuple[pd.DataFrame, Interval]:
        '''Read the table, sort and validate it. Returns (df, interval covered: [first, last] or empty).'''
        time_field = self.source.time_field

        df = pd.DataFrame(self.repo.read(table))
        if df.empty:
            return df, P.empty()
        df[time_field] = pd.to_datetime(df[time_field])
        df = df.sort_values(time_field).reset_index(drop=True)      # SQL cannot guarantee sorting
        interval = P.closed(df[time_field].iloc[0], df[time_field].iloc[-1])
        return df, interval


    def _validate(self, schema:type[pa.DataFrameModel], df:pd.DataFrame, what: str) -> None: 
        invalids = schema_validations(df, schema) 
        if not invalids.empty:
            raise ValueError(f"Ingestion of {what}: validation failed ({len(invalids)} failure(s))")

