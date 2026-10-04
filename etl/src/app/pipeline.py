import pandas as pd 
from .config import ETLConfig 
from .context import ETLContext 
from .interval import Interval 
from .errors import ( 
    ETLFailure, 
    ExtractionError, 
    TransformationError, 
    DiscontinuityError, 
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

    def run(self, interval:Interval): 
        curated_interval = self.config.repo.read(self.config.curated_table) 
        time_delta = self.config.time_delta 
        missing_interval = interval - curated_interval 
        # init context 
        self.context = ETLContext(
            interval=interval, 
            curated_interval=curated_interval, 
            missing_interval=missing_interval) 
        
        # extraction
        raw = self._extraction() 
        written = self.config.repo.upsert(self.config.raw_table, raw)

        # if len raw and len written not the same throw an error ?

        # transformation 
        trf, quarantined = self._transformation(raw) 
        self.config.repo.upsert(self.config.quarantine_table, quarantined) # already wrapped 

        # continuity validation 
        self._loading(trf) 
        return self._make_report(self.config, self.context) 



    def _extraction(self) -> pd.DataFrame: 
        table, interval = self.config.curated_table, self.context.interval 
        curated_interval = self.config.repo.read(table, interval) # create an comparable interval 

        missing_interval = interval - curated_interval 
        return self.config.source.fetch(missing_interval) 


    def _transformation(self, raw:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        valid_raw, quarantined_raw = self.config.pre_validation(raw)
        trf = self.config.transformation(valid_raw)
        valid_trf, quarantined_trf = self.config.post_validation(trf)

        quarantined = pd.concat([ 
                quarantine_wrap(quarantined_raw), 
                quarantine_wrap(quarantined_trf) 
            ]) # needs to be wrapped 
        return valid_trf, quarantined 


    def _continuity_validation(self, ts:pd.Series): 
        table, interval = self.config.curated_table, self.context.interval 
        curated_interval = self.config.repo.read(table, interval) 
        time_delta = self.config.time_delta 
        #if curated_interval + ts is continuous: 


    def _loading(self, data:pd.DataFrame): 
        self.config.repo.upsert(self.config.curated_table, data) 


    # replace this methods with a field selection over config.to_dict and context and concatenate them selectively? 
    def _make_report(config:ETLConfig, context:ETLContext) -> ETLReport:
        return ETLReport( 
            run_id = context.run_id,
            interval = context.interval, 

            start_time = context.start_time, 
            end_time= context.end_time, 

            n_raw = context.n_raw, 
            n_curated = context.n_curated,
            n_quarantined= context.n_quarantined,

            error = context.error, 

            pipeline_name = config.pipeline_name, 
            
            time_field = config.time_field, 
            time_delta = config.time_delta, 

            raw_table = config.raw_table, 
            curated_table = config.curated_table, 
            quarantine_table = config.quarantine_table, 

            schema = config.schema
        )


