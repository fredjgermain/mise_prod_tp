import numpy as np 
import pandas as pd 
from dataclasses import dataclass 
from typing import Callable
import pandera.pandas as pa
from portion import Interval



type Transformer = Callable[[pd.DataFrame, Interval], pd.DataFrame]     # fill gaps: one row per period
type Featurer = Callable[[pd.DataFrame], pd.DataFrame]                  # curated -> model columns
type FutureFetcher = Callable[[Interval], pd.DataFrame]                 # values (realized or forecasted) over an interval
type LagsAt = Callable[[np.ndarray, int], np.ndarray]                   # (y, i) -> lag values for position i



@dataclass(frozen=True)
class Source:
    '''A daily exogenous source (weather, holiday).'''
    table: str 
    time_field: str 
    time_delta: str 
    schema: type[pa.DataFrameModel]
    transformer: Transformer
    featurer: Featurer
    future: FutureFetcher
