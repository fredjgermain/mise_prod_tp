import pandas as pd 
import pandera.pandas as pa

from dataclasses import dataclass 
from portion import Interval 
from typing import Callable 


from common.app.ports import IRepository 


@dataclass
class ForecastConfig: 
    pipeline_name:str 
    
    time_field:str 
    time_delta:str 

    curated_table:str 
    
    forecast_table:str 
    report_table:str 

    repo:IRepository 

    feature_engineering:Callable[[pd.DataFrame, Interval], pd.DataFrame] 

    curated_schema:pa.DataFrameModel 
