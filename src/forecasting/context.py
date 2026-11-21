from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from portion import Interval
from xgboost import Booster, XGBRegressor


@dataclass
class ForecastContext:
    run_id: str

    # load_model
    model: XGBRegressor | None = None
    booster: Booster | None = None              # model.get_booster(): inplace_predict on numpy rows
    features: list[str] | None = None           # training columns, in training order

    # ingest_target
    now: pd.Timestamp | None = None             # current hour, floored
    last: pd.Timestamp | None = None            # last realized hour
    end: pd.Timestamp | None = None             # now + horizon
    history_interval: Interval | None = None    # [last - history_hours + 1h, last]: hours the lags read
    forecast_interval: Interval | None = None   # (last, end]: every hour to predict
    placeholders: pd.DataFrame | None = None    # (date, Y=0), one row per hour of forecast_interval
    y: np.ndarray | None = None                 # history Y, then one slot per future hour (filled while predicting)
    first: int | None = None                    # position in y of the first future hour

    # ingest_exog
    exog: pd.DataFrame | None = None            # weather + holiday features, one row per day

    # build_matrix
    X: np.ndarray | None = None                 # one row per future hour, model column order; lag columns filled per step
    lag_idx: list[int] | None = None            # positions of target.lag_cols in X
    times: pd.Series | None = None              # hour of each row of X

    # predict_next / forecast
    k: int = 0                                  # rows of X predicted so far
    forecasted: pd.DataFrame | None = None      # (time, Y_pred) over forecast_interval

    start_time: datetime | None = None
    end_time: datetime | None = None
    error: Exception | None = None
