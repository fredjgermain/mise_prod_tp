import pandas as pd 
from dataclasses import fields

from .config import ETLConfig 
from .context import ETLContext 
import portion as P
from portion import Interval

from .errors import ( 
    ETLError, 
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

    def run(self, interval:Interval, force:bool = False): 
        # init context 
        self.context = ETLContext(interval=interval, force=force) 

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
        valid_raw, quarantined_raw = self.config.pre_validation(raw)
        trf = self.config.transformation(valid_raw)
        valid_trf, quarantined_trf = self.config.post_validation(trf)

        quarantined = pd.concat([ 
                quarantine_wrap(quarantined_raw), 
                quarantine_wrap(quarantined_trf) 
            ]) # needs to be wrapped 
        # log( pipeline validated and transformed n_curated, and n_quarantined ... ) 
        return valid_trf, quarantined 



    def _loading(self, data:pd.DataFrame): 
        '''
        Load(upsert) curated data
        Upsert only affect newly fetch data, not the whole dataset. 
        '''
        self.config.repo.upsert(self.config.curated_table, data) 
        # log( pipeline loaded n data to curated ) 



    # test discontinuity from run. 
    def _discontinuity(self, s: pd.Series, freq: str | pd.Timedelta | None = None) -> pd.Series:
        ''' 
        takes a time serie and a timedelta (daily:1D, hourly:1h) 
        return time discontinuity 
        '''
        deltas = s.diff().dropna() 
        step = pd.Timedelta(freq) if freq is not None else deltas.min() 
        return s[s.diff() > step] 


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


