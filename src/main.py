import joblib
import numpy as np 
import pandas as pd 
from dataclasses import dataclass 
from typing import Callable
from xgboost import XGBRegressor
import pandera.pandas as pa
from common.app.ports import IRepository 
from common.utils import schema_validations
import portion as P
from portion import Interval

import sys
from dataclasses import dataclass
from pathlib import Path

import tyro

import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday
from common.infra.local_repository import LocalRepository
from forecasting.config import ExogSource, ForecastConfig, TargetSource
from forecasting.pipeline import ForecastPipeline
from init_db import DEFAULT_DB


MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.joblib"

TARGET = TargetSource(
    table=taxi.CURATED_TABLE,
    schema=taxi.TaxiCuratedSchema,
    future=taxi.taxi_future,
    calendar=taxi.calendar_features,
    lags_at=taxi.lags_at,
    lag_cols=taxi.LAG_COLS,
    history_hours=taxi.HISTORY_HOURS,
)
EXOG_SOURCES = [
    ExogSource(weather.CURATED_TABLE, weather.WeatherCuratedSchema,
               weather.weather_transformer, weather.weather_features, weather.weather_future),
    ExogSource(holiday.CURATED_TABLE, holiday.HolidayCuratedSchema,
               holiday.holiday_transformer, holiday.holiday_features, holiday.holiday_future),
]


def load_model(model_path:str) -> XGBRegressor: 
    return joblib.load(model_path)['model'] 



def cut_interval(interval: Interval, cut: pd.Timestamp, step: pd.Timedelta) -> tuple[Interval, Interval]:
    '''Split `interval` at `cut`: (part up to cut, included), (part from cut + step).'''
    left = interval & P.closed(-P.inf, cut)
    right = interval & P.closed(cut + step, P.inf)
    return left, right

# get archived + future within interval, must features future 


def ingest_forecast():
    pass 


def ingest(repo, table, schema, days:Interval) -> pd.DataFrame: 
    pass 



def _exog_days(self, source: ExogSource, days: Interval) -> pd.DataFrame:
    '''
    One curated-like row per day of `days`: stored rows where the table has them,
    source.future (+ transformer) for the days after the table's last one.
    '''
    date = self.config.date_field
    stored = self._read_curated(source.table, source.schema)
    stored_last = stored[date].max() if not stored.empty else pd.Timestamp(days.lower) - DAY
    known, unknown = cut_interval(days, stored_last, DAY)

    parts = []
    if not known.empty:
        parts.append(self._within(stored, known))
    if not unknown.empty:
        fetched = source.future(unknown).sort_values(date).reset_index(drop=True)
        parts.append(source.transformer(fetched, unknown))
    df = pd.concat(parts, ignore_index=True)
    self._validate(df, source.schema, f"{source.table} over {days}")     # sorted, no gap, no overlap


@dataclass
class ForecastCliDto:
    horizon: int = 24 * 15          # hours after now; weather forecasts reach 15 days ahead
    db: Path = DEFAULT_DB
    model: Path = MODEL_PATH



class Forecaster: 
    def __init__(self, lag_func:Callable[[np.ndarray], np.ndarray]): 
        self.Y_fore = np.array([]) 
        self.lag_func:Callable[[np.ndarray], np.ndarray] = lag_func 

    def forecast(self, model:XGBRegressor, Y_past:np.ndarray, X_future:np.ndarray) -> np.ndarray: # returns predicted values 
        forecasted = np.array([]) 
        a = len(forecasted) 
        while a < len(X_future): 
            a = len(forecasted) 
            _lags = self.lag_func( np.append(Y_past, forecasted) ) 
            b = min(a + len(_lags), len(X_future)) 
            if a < len(X_future): 
                _X_future = X_future[a:b] 
                _X_lagged = np.hstack((_lags, _X_future)) 
                y_pred = model.predict(_X_lagged) 

                forecasted = np.append(forecasted, y_pred) 
        return forecasted 



# need to know now, the horizon 



# ingest from archived values


# forecaster = Forecaster(lag_func=lag_func) 
# Y_fore = forecaster.forecast(model, Y, X_future) 
# #Y_fore = forecast( model, X_future=X_future, Y_past=Y ) 
# print(Y_fore) 
