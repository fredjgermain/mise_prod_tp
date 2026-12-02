import pandas as pd 
import pandera.pandas as pa

from dataclasses import dataclass
from portion import Interval 
from typing import Callable 


@dataclass
class DomainConfig: 
    pipeline_name:str 

    time_field:str 
    time_delta:str 

    raw_table:str 
    curated_table:str 
    
    fetcher:Callable[[Interval], pd.DataFrame] 
    transformer:Callable[[pd.DataFrame, Interval], pd.DataFrame] 

    raw_schema:pa.DataFrameModel 
    curated_schema:pa.DataFrameModel 