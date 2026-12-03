import joblib
import numpy as np 
import pandas as pd 
from dataclasses import dataclass 
from typing import Callable
from xgboost import XGBRegressor
import pandera.pandas as pa
from common.ports import IRepository 
from common.utils import schema_validations
import portion as P
from portion import Interval

import sys
from dataclasses import dataclass
from pathlib import Path

import tyro

import domain.weather as weather
import domain.taxi as taxi
import domain.holiday as holiday
from infra.local_repository import LocalRepository
from forecasting.config import ExogSource, ForecastConfig, TargetSource
from forecasting.pipeline import ForecastPipeline
from common.ingestor import Ingestor, SourceConfig

from init_db import DEFAULT_DB


MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.joblib"

taxi_source:SourceConfig = SourceConfig(
    raw_table = taxi.RAW_TABLE, 
    curated_table = taxi.CURATED_TABLE, 
    time_field = taxi.TIME_FIELD, 
    time_delta = taxi.TIME_DELTA, 
    raw_schema = taxi.TaxiRawSchema, 
    curated_schema=taxi.TaxiCuratedSchema, 
    fetcher= taxi.taxi_features, 
    transformer=taxi.taxi_transformer, 
    future_fetcher= taxi.taxi_future, 
    )


weather_source:SourceConfig = SourceConfig(
    raw_table = weather.RAW_TABLE, 
    curated_table = weather.CURATED_TABLE, 
    time_field = weather.TIME_FIELD, 
    time_delta = weather.TIME_DELTA, 
    raw_schema = weather.WeatherRawSchema, 
    curated_schema=weather.WeatherCuratedSchema, 
    fetcher= weather.weather_features, 
    transformer=weather.weather_transformer, 
    future_fetcher= weather.weather_future, 
    )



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



def load_model(model_path:str) -> XGBRegressor: 
    return joblib.load(model_path)['model'] 



@dataclass
class ForecastCliDto:
    horizon: int = 24 * 15          # hours after now; weather forecasts reach 15 days ahead
    db: Path = DEFAULT_DB
    model: Path = MODEL_PATH


weather_mixed  = P.closed(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-12-10"))   # 7 stored + 7 from the archive 

ing = Ingestor(DEFAULT_DB, weather_source) 
df = ing.ingest(weather_mixed) 


# need to know now, the horizon 



# ingest from archived values


# forecaster = Forecaster(lag_func=lag_func) 
# Y_fore = forecaster.forecast(model, Y, X_future) 
# #Y_fore = forecast( model, X_future=X_future, Y_past=Y ) 
# print(Y_fore) 
