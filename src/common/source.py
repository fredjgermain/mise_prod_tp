import numpy as np 
import pandas as pd 
from dataclasses import dataclass 
from typing import Callable
import pandera.pandas as pa
from portion import Interval



type Transformer = Callable[[pd.DataFrame, Interval], pd.DataFrame]     # fill gaps: one row per period
type Fetcher = Callable[[Interval], pd.DataFrame]                 # values (realized or forecasted) over an interval
type FutureFetcher = Callable[[Interval], pd.DataFrame]                 # values (realized or forecasted) over an interval
# type Featurer = Callable[[pd.DataFrame], pd.DataFrame]                  # curated -> model columns
# type LagsAt = Callable[[np.ndarray, int], np.ndarray]                   # (y, i) -> lag values for position i
type LagFunc = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True) 
class SourceConfig: 
    'Regroups source specific configurations from domain' 
    raw_table: str 
    curated_table: str 
    time_field: str 
    time_delta: str 
    raw_schema: type[pa.DataFrameModel] 
    curated_schema: type[pa.DataFrameModel] 
    fetcher: Fetcher 
    transformer: Transformer 
    future_fetcher: FutureFetcher 
    #featurer: Featurer
