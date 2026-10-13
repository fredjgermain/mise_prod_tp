import pandas as pd 
import pandera.pandas as pa

from dataclasses import dataclass 
from .ports import IDataSource, IRepository 
from typing import Callable 



@dataclass
class ETLConfig: 
    pipeline_name:str 
    
    time_field:str 
    time_delta:str 

    raw_table:str 
    curated_table:str 
    quarantine_table:str 

    source:IDataSource 
    repo:IRepository 

    #pre_validation:Callable[[pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]] 
    transformation:Callable[[pd.DataFrame], pd.DataFrame] 
    #post_validation:Callable[[pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]] 
    pre_validations:dict[ Exception, Callable[[pd.DataFrame], list[bool]]] 
    post_validations:dict[ Exception, Callable[[pd.DataFrame], list[bool]]] 

    schema:pa.DataFrameModel 
