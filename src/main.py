import numpy as np 
import pandas as pd 
from dataclasses import dataclass 
from typing import Callable, Any 
from xgboost import XGBRegressor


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



def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(ForecastCliDto, args=argv)

    config = ForecastConfig(
        horizon=args.horizon,
        model_path=args.model,
        repo=LocalRepository(str(args.db)),
        target=TARGET,
        exog_sources=EXOG_SOURCES,
        date_field=taxi.TIME_FIELD,
        time_field="time",
        target_field=taxi.Y_NAME,
        pred_field="Y_pred",
    )
    pipeline = ForecastPipeline(config)
    context = pipeline.run()

    forecasted = context.forecasted.copy()
    forecasted["upcoming"] = forecasted[config.time_field] >= context.now      # False: between last realized hour and now

    duration = (context.end_time - context.start_time).total_seconds()
    print(f"last realized {context.last} | now {context.now} | end {context.end}")
    print(f"{len(forecasted)} hours forecast in {duration:.2f} s "
          f"({(~forecasted['upcoming']).sum()} before now, {forecasted['upcoming'].sum()} from now)")
    print(forecasted)
    return 0


if __name__ == "__main__":
    sys.exit(main())


# forecaster = Forecaster(lag_func=lag_func) 
# Y_fore = forecaster.forecast(model, Y, X_future) 
# #Y_fore = forecast( model, X_future=X_future, Y_past=Y ) 
# print(Y_fore) 
