import numpy as np 
import pandas as pd 
from portion import Interval


from domain.holiday import holiday_features 
from domain.weather import weather_features 
from domain.taxi import calendar_features 

from common.utils import time_range

# LAGS ----------------------------------------------------
Y_NAME = 'Y'

SHORT_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168]
ROLLING_DAYS = [7, 14]
EWM_SPAN = 24

# every column lags_compute writes, in a fixed order (lags_at returns its values in this order)
LAG_COLS = (
    [f'lag_{lag}' for lag in SHORT_LAGS]
    + [f'rolling_{d}d_{stat}' for d in ROLLING_DAYS for stat in ('mean', 'std')]
    + ['lag_168_diff', 'ewm_24h']
)

# hours of history needed before an hour for its lag features to be complete:
# rolling_14d on Y.shift(1) reads the 336 hours before it
HISTORY_HOURS = max(ROLLING_DAYS) * 24


_EWM_ALPHA = 2 / (EWM_SPAN + 1)
_EWM_WEIGHTS = (1 - _EWM_ALPHA) ** np.arange(HISTORY_HOURS)[::-1]


def lags_from_end(y: np.ndarray) -> np.ndarray:
    '''
    LAG_COLS values for the hour right after y[-1], read from the end of y.
    Shape (1, len(LAG_COLS)): one row, ready to stack with the exogenous features of that hour.
    Needs len(y) >= HISTORY_HOURS; only the last HISTORY_HOURS values are read.
    '''
    if len(y) < HISTORY_HOURS:
        raise ValueError(f"lags_from_end: {len(y)} values, need at least {HISTORY_HOURS}")

    values = [y[-lag] for lag in SHORT_LAGS]
    for d in ROLLING_DAYS:
        window = y[-d * 24:]
        values += [window.mean(), window.std(ddof=1)]    # ddof=1, as pandas rolling std
    values.append(y[-168] - y[-1])                       # lag_168_diff
    past = y[-HISTORY_HOURS:]
    values.append((_EWM_WEIGHTS * past).sum() / _EWM_WEIGHTS.sum())     # ewm_24h 
    return np.array([values], dtype=float) 



# EXOG ---------------------------------------------------- 
def exog_features(interval:Interval, dfw:pd.DataFrame, dfh:pd.DataFrame) -> pd.DataFrame: 
    hourly = time_range(interval, '1h')

    _dfh = holiday_features(dfh) 
    _dfw = weather_features(dfw) 

    dfcalender = pd.DataFrame({'date':hourly}) 
    dfcalender = calendar_features(dfcalender) 

    dfexog = pd.merge(_dfh, _dfw, on='date', how='inner') 
    dfexog = pd.merge(dfcalender, dfexog, on='date', how='inner') 

    # validation for continuity ? 

    return dfexog


def features_engineering(interval:Interval, dft:pd.DataFrame, dfw:pd.DataFrame, dfh:pd.DataFrame) -> pd.DataFrame: 
    dfexog = exog_features(interval, dfw, dfh)
    
    return 


