import pandas as pd
from dataclasses import dataclass
from datetime import datetime
from portion import Interval
from xgboost import XGBRegressor


@dataclass
class ForecastContext:
    run_id: str

    # from the model file
    model: XGBRegressor | None = None
    features: list[str] | None = None            # training columns, in training order
    direct: bool = False                         # True: no short lags, one predict call

    # target series
    last: pd.Timestamp | None = None             # last realized hour
    historic_interval: Interval | None = None    # 
    forecast_interval: Interval | None = None      # (last, end]: every hour to predict
    completed: pd.DataFrame | None = None        # curated history + placeholders (date, Y)

    exog: pd.DataFrame | None = None             # weather + holiday features, one row per day
    forecasted: pd.DataFrame | None = None       # (time, Y_pred) over [start, end]

    start_time: datetime | None = None
    end_time: datetime | None = None

    error: Exception | None = None
