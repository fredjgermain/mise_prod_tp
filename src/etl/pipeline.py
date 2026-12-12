import pandas as pd 
import uuid
import json

from dataclasses import fields
from datetime import datetime

import pandera.pandas as pa

from .config import ETLConfig 
from .context import ETLContext 
import portion as P
from portion import Interval

from .errors import ( 
    ETLError, 
    ETLFailure, 
    ExtractionError, 
    TransformationError, 
    LoadingError, 
    ) 
from .report import ETLReport 
from common.utils import schema_validations



def to_records(df: pd.DataFrame) -> list[dict]:
    '''
    Converts dataframe to list[dict], compatible with repository. 
    Converts nan to None for compatibility with sql. 
    '''
    # object dtype so pandas keeps None instead of turning it back into nan/NaT
    return df.astype(object).where(df.notna(), None).to_dict("records")



def to_quarantine(data: pd.DataFrame, invalids: pd.DataFrame, run_id: str) -> pd.DataFrame:
    '''
    Reshape validation failures into QuarantineSchema: one record per invalid row.
    Errors on the same row are joined; frame-wide errors (no row index) get an empty payload.
    '''
    records = dict(zip(data.index, to_records(data)))      # index label -> row as dict (nan -> None)

    errors = (invalids['column'].astype(str) + ': ' + invalids['check'].astype(str))
    errors = errors.groupby(invalids['index'], dropna=False).agg('; '.join)

    return pd.DataFrame(
        [{
            'qid': str(uuid.uuid4()),
            'run_id': run_id,
            'payload': json.dumps(records.get(idx, {}), default=str),
            'error': error,
        } for idx, error in errors.items()],
        columns=['qid', 'run_id', 'payload', 'error'],
    )


class ETLPipeline: 
    def __init__(self, config:ETLConfig): 
        self.config = config 
        self.context = None 


    def monitor(self): 
        # monitor for schema drift, data drift, 
        # validate absence of invalid data in curated. 
        pass 


    def run(self, interval:Interval, refresh_raw:bool = False): # force: replace raw with freshly fetched data. 
        self._init_context(interval, refresh_raw) 

        try:
            raw = self._extraction() 
            trf = self._transformation(raw) 
            self._loading(trf) 
        
        except ETLError as e: # 
            self.context.error = e 
    
        report = self._make_report(self.config, self.context) 
        self._save_report(report) 
        return report 


    def _init_context(self, interval:Interval, refresh_raw:bool=False):
        self.context = ETLContext( 
                run_id=str(uuid.uuid4()), 
                start_time=datetime.now(), 
                interval=interval, 
                refresh_raw=refresh_raw) 


    def _raw_interval(self) -> Interval:
        '''Time span already in the raw table, as [min, max]. Empty if there is no raw data yet.'''
        table, tf = self.config.raw_table, self.config.time_field
        rows = self.config.repo.read(table, columns=[tf]) if self.config.repo.has_table(table) else []
        if not rows:
            return P.empty()
        times = [pd.Timestamp(r[tf]) for r in rows]
        return P.closed(min(times), max(times))


    def _read_raw(self, interval: Interval) -> pd.DataFrame:
        '''Raw rows inside `interval`, sorted: old and newly fetched alike.'''
        table, tf = self.config.raw_table, self.config.time_field
        df = pd.DataFrame(self.config.repo.read(table))
        if df.empty:
            return df
        df[tf] = pd.to_datetime(df[tf])
        df = df[df[tf].apply(lambda t: t in interval)]
        return df.sort_values(tf).reset_index(drop=True)




    # def _extraction(self) -> pd.DataFrame: 
    #     '''
    #     finds missing interval (queried interval - raw interval) 
    #     fetch and returns missing data points (including heading, tailing, mid intervals) 
    #     '''
    #     try:
    #         table, time_field, interval = self.config.raw_table, self.config.time_field, self.context.interval
    #         rows = self.config.repo.read(table, columns=[time_field]) if self.config.repo.has_table(table) else []
    #         if rows:
    #             raw_time = [r[time_field] for r in rows]
    #             raw_interval = P.closed(min(raw_time), max(raw_time))
    #         else:
    #             raw_interval = P.empty()     # no raw data yet 

    #         self.context.fetch_interval = interval if self.context.refresh_raw else interval - raw_interval 

    #         if not self.context.fetch_interval.empty: 
    #             ftch = self.config.fetcher(self.context.fetch_interval) 
    #             self.context.n_fetched = len(ftch) 
    #             if not ftch.empty: 
    #                 self.config.repo.upsert(self.config.raw_table, to_records(ftch)) 

    #         raw = self._read_raw(interval) 
    #         self.context.n_raw = len(raw) 
    #         return raw 
    #     except Exception as e: 
    #         raise ExtractionError(table=table, interval=interval) from e 


    def _extraction(self) -> pd.DataFrame: 
        '''
        finds missing interval (queried interval - raw interval) 
        fetch and returns missing data points (including heading, tailing, mid intervals) 
        '''
        try:
            table, interval = self.config.raw_table, self.context.interval 
            # rows = self.config.repo.read(table, columns=[time_field]) if self.config.repo.has_table(table) else []
            # if rows:
            #     raw_time = [r[time_field] for r in rows]
            #     raw_interval = P.closed(min(raw_time), max(raw_time))
            # else:
            #     raw_interval = P.empty()     # no raw data yet 

            self.context.fetch_interval = interval if self.context.refresh_raw else interval - self._raw_interval() 

            if not self.context.fetch_interval.empty: 
                ftch = self.config.fetcher(self.context.fetch_interval) 
                self.context.n_fetched = len(ftch) 
                if not ftch.empty: 
                    self.config.repo.upsert(self.config.raw_table, to_records(ftch)) 

            raw = self._read_raw(interval) 
            self.context.n_raw = len(raw) 
            return raw 
        except Exception as e: 
            raise ExtractionError(table=table, interval=interval) from e 



    def _transformation(self, raw:pd.DataFrame) -> pd.DataFrame:
        '''
        takes raw data 
        pre-validate, transform, post-validate 
        returns transformed validated data and quarantined data 
        '''
        # log( pipeline validation and transformation ... ) 
        if raw.empty: 
            return pd.DataFrame() 

        # pre validation 
        #invalids = self._validations(raw, self.config.raw_schema) 
        invalids = schema_validations(raw, self.config.raw_schema) 
        self._quarantine(to_quarantine(raw, invalids, self.context.run_id)) 
        # !! blocks if invalids data points are present. 

        try:
            trf = self.config.transformer(raw, self.context.interval) 
        except Exception as e:
            raise TransformationError('Error in transformation function') from e 

        # post validation 
        #invalids = self._validations(trf, self.config.curated_schema) 
        invalids = schema_validations(trf, self.config.curated_schema) 
        self._quarantine(to_quarantine(trf, invalids, self.context.run_id))  # issue 4: raises if any row is invalid, blocks the load
        return trf



    # def _validations(self, data:pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame:
    #     try:
    #         schema.validate(data, lazy=True)
    #         return pd.DataFrame(columns=['index', 'column', 'check', 'error_type'])
    #     except pa.errors.SchemaErrors as e:
    #         cases:pd.DataFrame = e.failure_cases
    #         df = cases[['index', 'column', 'check']].reset_index(drop=True)
    #         df['error_type'] = pa.errors.SchemaErrors.__name__
    #         return df



    def _quarantine(self, quarantine:pd.DataFrame) -> pd.DataFrame:
        if not quarantine.empty: 
            table = self.config.quarantine_table
            try:
                self.config.repo.upsert(self.config.quarantine_table, to_records(quarantine)) # already wrapped 
                self.context.n_quarantined = len(quarantine) 
            except Exception as e:
                raise TransformationError('Quarantine of invalid rows failed', table=table) from e 
            raise TransformationError('Validation errors, check quarantined rows', table=table, n_rows=self.context.n_quarantined) 



    def _loading(self, data:pd.DataFrame): 
        '''
        Load(upsert) curated data
        Upsert only affect newly fetch data, not the whole dataset. 
        '''
        if data.empty:
            return
        table = self.config.curated_table
        try:
            curated = self.config.repo.upsert(table, to_records(data)) 
            self.context.n_curated = len(pd.DataFrame(curated)) 
        except Exception as e:
            raise LoadingError(table=table, n_rows=len(data)) from e 


    def _make_report(self, config:ETLConfig, context:ETLContext) -> ETLReport:
        end_time = datetime.now()

        # destructure config and context into an ETLReport
        names = {f.name for f in fields(ETLReport)}
        values = {k:v for k,v in (vars(config) | vars(context)).items() if k in names}
        return ETLReport(**(values | {
            'end_time': end_time,
            'duration_s': (end_time - context.start_time).total_seconds(),
        }))
    

    def _report_record(self, report: ETLReport) -> dict:
        '''Flatten an ETLReport into one ETLReportSchema row.'''
        row = dict(vars(report))
        e = row.pop('error')
        return row | {
            'interval': P.to_string(report.interval, conv=lambda t: pd.Timestamp(t).isoformat()),
            'raw_schema': report.raw_schema.__name__,
            'curated_schema': report.curated_schema.__name__,
            'status': 'failed' if e else 'success',
            'error_type': type(e).__name__ if e else None,
            'error': str(e) if e else None,
        }


    def _save_report(self, report: ETLReport) -> None:
        try:
            #self.config.repo.create_table(REPORT_TABLE, ETLReportSchema, [REPORT_PK])
            self.config.repo.upsert(self.config.report_table, [self._report_record(report)])
        except Exception as e:
            print(f"[Report] could not save report {report.run_id}: {e}")   # never hide the run's own error


