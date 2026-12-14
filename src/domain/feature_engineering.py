import numpy as np 
import pandas as pd 
from portion import Interval 

from domain.holiday import holiday_features 
from domain.weather import weather_features 

from common.utils import time_range 



def calendar_features(_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Features that only depend on the timestamp. Input: curated taxi (hourly "date", Y).
    Output: "time" (hourly), "date" (normalized day, merge key), calendar columns and dummies.
    Not idempotent ("date" is normalized), so it refuses its own output.
    '''
    # if 'time' in _df.columns:
    #     raise ValueError("calendar_features: input already has a 'time' column; pass curated data (date, Y)")

    df = _df.copy()
    df['hour'] = df[TIME_FIELD].dt.hour
    df['month'] = df[TIME_FIELD].dt.month
    df['date'] = df[TIME_FIELD].dt.normalize()
    df['dayofweek'] = df['date'].dt.day_of_week

    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['is_rush_morning'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
    df['is_rush_evening'] = ((df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Fixed category sets: the dummy columns don't depend on which values the frame contains
    # (a one-week forecast still gets every month_*, hour_* and dayofweek_* column).
    df['month'] = pd.Categorical(df['month'], categories=range(1, 13))
    df['hour'] = pd.Categorical(df['hour'], categories=range(24))
    df['dayofweek'] = pd.Categorical(df['dayofweek'], categories=range(7))

    df = pd.get_dummies(df, columns=['month'], drop_first=True, dtype=int)
    df = pd.get_dummies(df, columns=['hour'], drop_first=True, dtype=int)
    df = pd.get_dummies(df, columns=['dayofweek'], drop_first=True, dtype=int)
    return df


def calendar_columns() -> list[str]:
    '''Names of the feature columns calendar_features adds, in its order (the "calendar" feature set).
    Read from calendar_features itself, so the list follows any change to it.'''
    probe = calendar_features(pd.DataFrame({TIME_FIELD: [pd.Timestamp("2000-01-01")]}))
    return [c for c in probe.columns if c not in (TIME_FIELD, 'date')]


# LAGS ---------------------------------------------------- 
#Y_NAME = 'Y'

TARGET = 'Y' 
TIME_FIELD = 'time' 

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



def lags_compute(_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Lag, rolling and EWM columns (LAG_COLS) computed from Y.
    Rows must be consecutive hours, sorted by time.
    Idempotent: it only reads Y and only (over)writes LAG_COLS.
    '''
    df = _df.copy()
    y = df['Y'].astype(float)
    past = y.shift(1)                                    # windows end at the previous hour

    for lag in SHORT_LAGS:
        df[f'lag_{lag}'] = y.shift(lag)
    for d in ROLLING_DAYS:
        df[f'rolling_{d}d_mean'] = past.rolling(d * 24).mean()
        df[f'rolling_{d}d_std'] = past.rolling(d * 24).std()
    df['lag_168_diff'] = df['lag_168'] - df['lag_1']     # week-over-week change
    df['ewm_24h'] = past.ewm(span=EWM_SPAN).mean()
    return df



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
    '''
    '''
    hourly = time_range(interval, '1h') 

    _dfh = holiday_features(dfh) 
    _dfw = weather_features(dfw) 

    dfcalender = pd.DataFrame({'time':hourly}) 
    dfcalender = calendar_features(dfcalender) 

    dfexog = pd.merge(_dfh, _dfw, on='date', how='inner') 
    dfexog = pd.merge(dfcalender, dfexog, on='date', how='inner') 

    # exclude column 'date' no longer used in feature engineering, uses 'time' hourly instead 
    dfexog = dfexog.drop(columns=['date'])
    # validation for continuity ? 

    return dfexog



# TRAINING ================================================ 
def features_engineering(interval:Interval, dft:pd.DataFrame, dfw:pd.DataFrame, dfh:pd.DataFrame) -> pd.DataFrame: 
    '''Used by training 
    - compute exog_features 
    - computes lags over dataset 
    - return fully featured engineered dataset 
    '''

    dfexog = exog_features(interval, dfw, dfh) 
    dflags = lags_compute(dft) 
    exog_col = dfexog.drop(columns=[TIME_FIELD]).columns 
    lags_col = dflags.drop(columns=[TIME_FIELD, TARGET]).columns 
    features = [*list(lags_col), *list(exog_col)] 

    cols_order = [TIME_FIELD, TARGET, *features] 
    dffeatured = pd.merge(dfexog, dflags, on=TIME_FIELD, how='inner')[cols_order] 
    return dffeatured, features


