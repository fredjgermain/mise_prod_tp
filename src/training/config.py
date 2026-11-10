import pandas as pd
import pandera.pandas as pa

from dataclasses import dataclass
from datetime import datetime
from typing import Callable 

from common.app.ports import IRepository 



@dataclass 
class TrainerConfig: 
    start:datetime 
    end:datetime 
    split:datetime
    params:dict 

    time_field:str 
    target:str 
    pred:str 
    test_years:list[int] 
    repo:IRepository 

    sources: list[ tuple[str, pa.DataFrameModel, Callable[[pd.DataFrame], pd.DataFrame]] ] 
    
    ljung_box_lag: int = 24 
