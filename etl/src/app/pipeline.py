import pandas as pd 
import numpy as np 
import uuid
from dataclasses import fields
from datetime import datetime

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
from .ports import ( 
    IDataSource, 
    IRepository, 
    IDataSourceError, 
    IRepositoryError, 
    ) 



def quarantine_wrap(data:pd.DataFrame) -> pd.DataFrame: 
    return data 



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
            written = self.config.repo.upsert(self.config.raw_table, ext) 

            # transformation 
            trf, quarantined = self._transformation(ext) 
            self.config.repo.upsert(self.config.quarantine_table, quarantined) # already wrapped 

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
                interval=interval, 
                refresh_raw=refresh_raw) 



    def _extraction(self) -> pd.DataFrame: 
        '''
        finds missing interval (queried interval - raw interval) 
        fetch and returns missing data points (including heading, tailing, mid intervals) 
        '''
        # log( pipeline extraction ... ) 
        # find missing time intervals. 
        table, time_field, interval = self.config.raw_table, self.config.time_field, self.context.interval 
        raw_time = self.config.repo.read(table, time_field) # get raw time serie 
        raw_interval = P.closed(min(raw_time), max(raw_time)) # create raw time interval 
        
        # ! min, max are not enought if there are gaps between min and max. 
        # ! how to capture all the gaps and make an intervals from them. 

        missing_interval = interval - raw_interval 

        ext = self.config.source.fetch(missing_interval) 
        # log( pipeline extracted n_raw ... ) 
        return ext



    def _transformation(self, raw:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        '''
        takes raw data 
        pre-validate, transform, post-validate 
        returns transformed validated data and quarantined data 
        '''
        # log( pipeline validation and transformation ... )  
        transformation = self.config.transformation       
        pre_validations = self.config.pre_validations 
        post_validations = self.config.post_validations 
        schema = self.config.schema 

        # pre validation 
        #prev_valid, pre_quarantined = self._validations(raw, pre_validations) 
        trf = transformation(raw) if transformation else raw 
        valid, quarantined  = self._validations(trf, post_validations) 

        # post validation 

        # log( pipeline validated and transformed n_curated, and n_quarantined ... ) 
        return valid, quarantined 



    def _validations(self, data: pd.DataFrame, validations:dict) -> tuple[pd.DataFrame, pd.DataFrame]:
        '''
        part with Claude 
        '''
        valid_mask = np.ones(len(data), dtype=bool)
        parts = []
        for error, validation in validations.items():
            passed = np.asarray(validation(data), dtype=bool)
            valid_mask &= passed
            failed = data[~passed]
            parts.append(pd.DataFrame({
                "payload": failed.to_dict("records"),
                "error": error.__name__,
            }, index=failed.index))

        quarantined = pd.concat(parts) if parts else pd.DataFrame(columns=["payload", "error"])
        quarantined["run_id"] = self.context.run_id
        return data[valid_mask], quarantined
            
        

    def _loading(self, data:pd.DataFrame): 
        '''
        Load(upsert) curated data
        Upsert only affect newly fetch data, not the whole dataset. 
        '''
        self.config.repo.upsert(self.config.curated_table, data) 
        # log( pipeline loaded n data to curated ) 



    def _make_report(config:ETLConfig, context:ETLContext) -> ETLReport:
        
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


