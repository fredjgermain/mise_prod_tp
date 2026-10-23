from dataclasses import dataclass
from datetime import datetime 
from portion import Interval
import pandera.pandas as pa


@dataclass
class ETLReport:
    run_id:str
    interval:Interval # tuple[datetime, datetime] 

    start_time:datetime 
    end_time:datetime 

    n_raw:int 
    n_curated:int 
    n_quarantined:int 


    pipeline_name:str 
    
    time_field:str 
    time_delta:str 

    raw_table:str 
    curated_table:str 
    quarantine_table:str 

    raw_schema:pa.DataFrameModel 
    curated_schema:pa.DataFrameModel 
    
    error:Exception | None = None 