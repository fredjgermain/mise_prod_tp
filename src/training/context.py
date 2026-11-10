import pandas as pd 
from dataclasses import dataclass 
from datetime import datetime 
from xgboost import XGBRegressor

# change to dataclass for convenience ? 
@dataclass 
class TrainerContext: 
    run_id:str 

    trainset:pd.DataFrame | None = None
    testset:pd.DataFrame | None = None
    features:list[str] | None = None
    split:datetime | None = None
    model: XGBRegressor | None = None
    
    start_time:datetime | None = None 
    end_time:datetime | None = None 

    error:Exception | None = None 
