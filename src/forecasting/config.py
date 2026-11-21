from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pandera.pandas as pa
from portion import Interval

from common.app.ports import IRepository


type Transformer = Callable[[pd.DataFrame, Interval], pd.DataFrame]     # fill gaps: one row per period
type Featurer = Callable[[pd.DataFrame], pd.DataFrame]                  # curated -> model columns
type FutureFetcher = Callable[[Interval], pd.DataFrame]                 # values (realized or forecasted) over an interval
type LagsAt = Callable[[np.ndarray, int], np.ndarray]                   # (y, i) -> lag values for position i


@dataclass(frozen=True)
class TargetSource:
    '''The series to forecast (taxi). Every domain-specific function comes from here.'''
    table: str                          # curated table
    schema: type[pa.DataFrameModel]     # curated schema (sorted, continuous)
    future: FutureFetcher               # placeholder rows (date, Y=0) for the hours to forecast
    calendar: Featurer                  # features known in advance (time, date, calendar dummies)
    lags_at: LagsAt                     # lag features of one position, read from the y array
    lag_cols: list[str]                 # columns lags_at returns, in its order
    history_hours: int                  # hours lags_at reads before a position


@dataclass(frozen=True)
class ExogSource:
    '''A daily exogenous source (weather, holiday).'''
    table: str
    schema: type[pa.DataFrameModel]
    transformer: Transformer
    featurer: Featurer
    future: FutureFetcher


@dataclass
class ForecastConfig:
    horizon: int                        # hours after now (floored to the hour) to forecast up to

    model_path: Path                    # joblib file written by training
    repo: IRepository

    target: TargetSource
    exog_sources: list[ExogSource]

    date_field: str                     # "date": time column of the curated tables, daily merge key once featurized
    time_field: str                     # "time": hourly timestamp written by target.calendar
    target_field: str                   # "Y"
    pred_field: str                     # "Y_pred"
