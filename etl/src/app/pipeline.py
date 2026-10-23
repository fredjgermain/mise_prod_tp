import pandas as pd 
import uuid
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

        # log( pipeline start ... ) 
        try:
            # extraction
            ext = self._extraction() 

            # transformation 
            trf = self._transformation(ext) 

            # loading 
            self._loading(trf) 
            return self._make_report(self.config, self.context) 
        
        except ETLError as e: # 
            self.context.error = e 
            # log( pipeline error ... ) 
            return self._make_report(self.config, self.context)


    def _init_context(self, interval:Interval, refresh_raw:bool):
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
            #raw_time = self.config.repo.read(table, time_field) # get raw time serie 
            if self.config.repo.has_table(table): 
                raw_time = pd.DataFrame(self.config.repo.read(table, columns=[time_field]))[time_field] 
                raw_interval = P.closed(min(raw_time), max(raw_time)) # create raw time interval 
            else: 
                raw_interval = interval 

            # ! min, max are not enought if there are gaps between min and max. 
            # ! how to capture all the gaps and make an intervals from them. 
            self.context.missing_interval = interval - raw_interval 

            ext = self.config.fetcher(interval) 
            self.config.repo.upsert(self.config.raw_table, to_records(ext)) 
            return ext
        except:
            raise ExtractionError()



    def _transformation(self, raw:pd.DataFrame) -> pd.DataFrame:
        '''
        takes raw data 
        pre-validate, transform, post-validate 
        returns transformed validated data and quarantined data 
        '''
        # log( pipeline validation and transformation ... )  

        # pre validation 
        invalids = self._validations(raw, self.config.raw_schema) 
        self._quarantine(raw.loc[invalids.index]) # if not empty raise exception and block transformation

        try:
            trf = self.config.transformer(raw, self.context.interval) 
        except:
            raise TransformationError('Error in transformation function') 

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
            try:
                self.config.repo.upsert(self.config.quarantine_table, to_records(quarantine)) # already wrapped 
            except:
                raise TransformationError('Quarantine of invalid rows failed') 
            raise TransformationError('Validation errors, check quarantined rows') 



    def _loading(self, data:pd.DataFrame): 
        '''
        Load(upsert) curated data
        Upsert only affect newly fetch data, not the whole dataset. 
        '''
        try:
            self.config.repo.upsert(self.config.curated_table, to_records(data)) 
            # log( pipeline loaded n data to curated ) 
        except:
            raise LoadingError()



    def _make_report(self, config:ETLConfig, context:ETLContext) -> ETLReport:
        
        # destructure config and context into an ETLReport
        names = {f.name for f in fields(ETLReport)}
        return ETLReport(
            **{k:v for k,v in (vars(config) | vars(context)).items() if k in names}
        )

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


