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
        # init context 
        self._init_context(interval, refresh_raw) 

        print(f"[Running - {self.config.pipeline_name}]") 
        try:
            # extraction
            ext = self._extraction() 
            print(f"[Extraction - {ext.shape}, target table {self.config.raw_table}]") 

            # transformation 
            trf = self._transformation(ext) 
            print(f"[Transformation - {trf.shape}]") 

            # loading 
            print(f"[Loading - target table {self.config.curated_table}]") 
            self._loading(trf) 
            print(f"[Complete]") 
            return self._make_report(self.config, self.context) 
        
        except ETLError as e: # 
            self.context.error = e 
            print(f"[ETL error] {e}") 
            # log( pipeline error ... ) 
            return self._make_report(self.config, self.context)


    def _init_context(self, interval:Interval, refresh_raw:bool=False):
        self.context = ETLContext( 
                run_id=str(uuid.uuid4()), 
                start_time=datetime.now(), 
                interval=interval) 



    def _extraction(self) -> pd.DataFrame: 
        '''
        finds missing interval (queried interval - raw interval) 
        fetch and returns missing data points (including heading, tailing, mid intervals) 
        '''
        # log( pipeline extraction ... ) 
        # find missing time intervals. 
        try:
            table, time_field, interval = self.config.raw_table, self.config.time_field, self.context.interval
            rows = self.config.repo.read(table, columns=[time_field]) if self.config.repo.has_table(table) else []
            if rows:
                raw_time = [r[time_field] for r in rows]
                raw_interval = P.closed(min(raw_time), max(raw_time))
            else:
                raw_interval = P.empty()     # no raw data yet
            
            # ! min, max are not enought if there are gaps between min and max. 
            # ! how to capture all the gaps and make an intervals from them. 
            self.context.missing_interval = interval - raw_interval 

            ext = self.config.fetcher(interval) 
            self.config.repo.upsert(self.config.raw_table, to_records(ext)) 
            return ext
        except Exception as e: 
            raise ExtractionError(table=table, interval=interval) from e 



    def _transformation(self, raw:pd.DataFrame) -> pd.DataFrame:
        '''
        takes raw data 
        pre-validate, transform, post-validate 
        returns transformed validated data and quarantined data 
        '''
        # log( pipeline validation and transformation ... )  

        # pre validation 
        # invalids = self._validations(raw, self.config.raw_schema) 
        # self._quarantine(raw.loc[invalids.index]) # if not empty raise exception and block transformation
        invalids = self._validations(raw, self.config.raw_schema)
        self._quarantine(to_quarantine(raw, invalids, self.context.run_id))

        try:
            trf = self.config.transformer(raw, self.context.interval) 
        except Exception as e:
            raise TransformationError('Error in transformation function') from e 

        # post validation 
        invalids = self._validations(trf, self.config.curated_schema) 
        self._quarantine(trf.loc[invalids.index]) # if not empty raise exception and block transformation 
        return trf



    def _validations(self, data:pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame:
        try:
            schema.validate(data, lazy=True)
            return pd.DataFrame(columns=['index', 'column', 'check', 'error_type'])
        except pa.errors.SchemaErrors as e:
            cases:pd.DataFrame = e.failure_cases
            df = cases[['index', 'column', 'check']].reset_index(drop=True)
            df['error_type'] = pa.errors.SchemaErrors.__name__
            return df



    def _quarantine(self, quarantine:pd.DataFrame) -> pd.DataFrame:
        if not quarantine.empty: 
            table = self.config.quarantine_table
            try:
                self.config.repo.upsert(self.config.quarantine_table, to_records(quarantine)) # already wrapped 
            except Exception as e:
                raise TransformationError('Quarantine of invalid rows failed', table=table) from e 
            raise TransformationError('Validation errors, check quarantined rows', table=table, n_rows=len(quarantine)) 



    def _loading(self, data:pd.DataFrame): 
        '''
        Load(upsert) curated data
        Upsert only affect newly fetch data, not the whole dataset. 
        '''
        table = self.config.curated_table
        try:
            self.config.repo.upsert(table, to_records(data)) 
            # log( pipeline loaded n data to curated ) 
        except Exception as e:
            raise LoadingError(table=table, n_rows=len(data)) from e 


    def _make_report(self, config:ETLConfig, context:ETLContext) -> ETLReport:
        
        # destructure config and context into an ETLReport
        names = {f.name for f in fields(ETLReport)}
        return ETLReport(
            **{k:v for k,v in (vars(config) | vars(context)).items() if k in names}
        )
    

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

    # # replace this methods with a field selection over config.to_dict and context and concatenate them selectively? 
    # def _make_report(config:ETLConfig, context:ETLContext) -> ETLReport:
    #     return ETLReport( 
    #         run_id = context.run_id,
    #         interval = context.interval, 

    #         start_time = context.start_time, 
    #         end_time= context.end_time, 

    #         n_raw = context.n_raw, 
    #         n_curated = context.n_curated,
    #         n_quarantined= context.n_quarantined,

    #         error = context.error, 

    #         pipeline_name = config.pipeline_name, 
            
    #         time_field = config.time_field, 
    #         time_delta = config.time_delta, 

    #         raw_table = config.raw_table, 
    #         curated_table = config.curated_table, 
    #         quarantine_table = config.quarantine_table, 

    #         schema = config.schema
    #     )


