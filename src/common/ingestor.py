import pandas as pd 
import pandera.pandas as pa
import portion as P
from portion import Interval 

#from infra.factory import make_repository 
from common.ports import IRepository 
from common.utils import schema_validations, cut_interval, snap_interval
#from infra.local_repository import LocalRepository 
from common.source import SourceConfig 



class Ingestor: 
    def __init__(self, repo: IRepository, source:SourceConfig): 
        #self.repo:IRepository = LocalRepository(str(db)) 
        self.repo:IRepository = repo 
        self.source:SourceConfig = source 

    def ingest_raw(self) -> tuple[pd.DataFrame, Interval]:
        table, schema = self.source.raw_table, self.source.raw_schema
        df, interval = self._ingest_table(table, schema) 
        self._validate(schema, df, f"{table}")     # stored + future: no gap, no overlap
        return df, interval
    
    def ingest_curated(self) -> tuple[pd.DataFrame, Interval]:
        table, schema = self.source.curated_table, self.source.curated_schema
        df, interval = self._ingest_table(table, schema) 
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
        interval = snap_interval(interval, time_delta)      # hourly interval -> every day it touches (daily sources)
        df, _ = self.ingest_curated() 
        stored_last = df[time_field].max() if not df.empty else pd.Timestamp(interval.lower) - pd.Timedelta(time_delta) 
        past, future = cut_interval(interval, stored_last, time_delta) 

        parts = [] 
        if not past.empty: 
            parts.append(df[df[time_field].apply(lambda t: t in past)]) 
        if not future.empty and not block_future:                       # weather_future returns a frame without columns for an empty interval
            parts.append(self.fetch_future(future)) 
        if not parts:                                       # nothing stored in the interval, future blocked (issue 2)
            return self._empty(schema)
        result = pd.concat(parts, ignore_index=True) 
        self._validate(schema, result, f"{self.source.curated_table} over {interval}")     # stored + future: no gap, no overlap
        return result


    def _ingest_table(self, table: str, schema: type[pa.DataFrameModel]) -> tuple[pd.DataFrame, Interval]:
        '''Read the table and sort it. Returns (df, interval covered: [first, last] or empty).'''
        time_field = self.source.time_field

        df = pd.DataFrame(self.repo.read(table))
        if df.empty:                                        # an empty table reads as a frame without columns (issue 3)
            return self._empty(schema), P.empty()
        df[time_field] = pd.to_datetime(df[time_field])
        df = df.sort_values(time_field).reset_index(drop=True)      # SQL cannot guarantee sorting
        interval = P.closed(df[time_field].iloc[0], df[time_field].iloc[-1])
        return df, interval


    @staticmethod
    def _empty(schema: type[pa.DataFrameModel]) -> pd.DataFrame:
        '''Empty frame with the columns of the schema.'''
        return pd.DataFrame(columns=list(schema.to_schema().columns))


    def _validate(self, schema:type[pa.DataFrameModel], df:pd.DataFrame, what: str) -> None: 
        if df.empty:                                        # nothing to validate (dataframe checks need rows)
            return
        invalids = schema_validations(df, schema) 
        if not invalids.empty:
            raise ValueError(f"Ingestion of {what}: validation failed ({len(invalids)} failure(s))")

