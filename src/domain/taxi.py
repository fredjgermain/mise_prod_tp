import pandas as pd 
import numpy as np 
import io 
import time 
import requests 
from portion import Interval 
from datetime import datetime 

# For schema validation 
import pandera.pandas as pa 
from pandera.typing import Series 

from .utils import normalize_columns 


# TIME FIELDS -----------------------------------------------------------------
TIME_FIELD = 'time' 
TIME_DELTA = '1h' 

RAW_TABLE = 'raw_taxi' 
CURATED_TABLE = 'curated_taxi' 
PIPELINE_NAME = 'taxi_pipeline' 


# SCHEMA ----------------------------------------------------------------------
class TaxiRawSchema(pa.DataFrameModel): 
  # date (hourly): should always be unique 
  time: Series[pa.DateTime] = pa.Field(unique=True) 

  # Y:aggregate taxi demand. 
  Y: Series[int] = pa.Field(ge=0, default=0) # 0+ 


  # Dataframe wise validation -----------
  @pa.dataframe_check
  def dates_sorted(cls, df: pd.DataFrame) -> bool:
    return df[TIME_FIELD].is_monotonic_increasing



class TaxiCuratedSchema(pa.DataFrameModel): 
  # date (hourly): should always be unique 
  time: Series[pa.DateTime] = pa.Field(unique=True) 

  # Y:aggregate taxi demand. 
  Y: Series[int] = pa.Field(ge=0, default=0) # 0+ 

  
  # Dataframe wise validation -----------
  @pa.dataframe_check
  def dates_sorted(cls, df: pd.DataFrame) -> bool:
    return df[TIME_FIELD].is_monotonic_increasing

  # useable for continuity, output is FIXABLE post-hoc. 
  @pa.dataframe_check
  def dates_continuous(cls, df: pd.DataFrame) -> bool:
    expected = pd.date_range(
      start=df[TIME_FIELD].min(),
      end=df[TIME_FIELD].max(),
      freq="h",
    )
    return df[TIME_FIELD].is_unique and pd.DatetimeIndex(df[TIME_FIELD]).equals(expected)



# FETCHER ---------------------------------------------------------------------
def taxi_fetcher(interval:Interval) -> pd.DataFrame:
    # limit interval between min 2022-01-01 and today
    
    prefix = 'green_tripdata'
    df =  pd.concat([
      taxi_fetch_realized(
        prefix = prefix, 
        start=pd.Timestamp(i.lower).strftime("%Y-%m-%d"),
        end=pd.Timestamp(i.upper).strftime("%Y-%m-%d") 
      ) for i in interval])

    if df.empty:      # no month published yet for this interval
      return pd.DataFrame({TIME_FIELD: pd.Series(dtype='datetime64[ns]'), 'Y': pd.Series(dtype=int)})

    in_interval = df[TIME_FIELD].apply(lambda d: d in interval)
    return df[in_interval].reset_index(drop=True)


def fetch_taxi_data(base_url:str, prefix:str, year:int, month:int, retries:int=2) -> pd.DataFrame: 
    if retries <=0: 
      raise Exception('[FETCHING FAILURE] reties exhausted') 
    try:
      print(f"[FETCHING] {prefix}_{year:04d}-{month:02d}.parquet") 
      filename = f"{prefix}_{year:04d}-{month:02d}.parquet" 
      url = f"{base_url}{filename}" 
      response = requests.get(url, timeout=30) 
      response.raise_for_status()  # raises HTTPError for 4xx/5xx 
      time.sleep(0.5) 
      return pd.read_parquet(io.BytesIO(response.content)) 
    except:
      time.sleep(0.5) 
      return fetch_taxi_data(base_url, prefix, year, month, retries-1) 


def taxi_fetch_realized(prefix:str, start:str=None, end:str=None) -> pd.DataFrame: 
    start = start or '2022-01-01'
    end = end or datetime.now().strftime("%Y-%m-%d")
    
    BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/" 
    #PREFIXES = ['yellow_tripdata', 'green_tripdata'] 
    
    yms = [(d.year, d.month) for d in pd.period_range(start, end, freq="M")] 
    
    dfs = [] 
    for y, m in yms: 
      try:
        df = fetch_taxi_data(BASE_URL, prefix, y, m) 
        df = taxi_wrangle(df, y, m) # minor transformation
        dfs.append(df) 
      except:
        break
    if not dfs: 
      return pd.DataFrame() 
    df = pd.concat(dfs) 
    return df



def taxi_wrangle(df:pd.DataFrame, year:int, month:int) -> pd.DataFrame: 
    rename_map = { 'lpep_pickup_datetime':TIME_FIELD } 
    
    # ! Rename and reduce 
    #rename_map = { o:n for o,n in RENAME_MAP.items() if o in list(df.columns)} 
    df = normalize_columns(df.rename(columns=rename_map)) 
    df = df[[TIME_FIELD]] 
    
    # ! mismatching pickup_datetime 
    outside = (df[TIME_FIELD].dt.year != year) | (df[TIME_FIELD].dt.month != month) 
    df = df[~outside] 
    
    # ! groupby hour 
    df['ds'] = df[TIME_FIELD].dt.floor('h') 
    target = df.groupby('ds').size().rename('Y').to_dict() 
    df = pd.DataFrame({TIME_FIELD:list(target.keys()), 'Y':list(target.values())}) 
    return df 



# TRANSFORMER -----------------------------------------------------------------
def taxi_transformer(data: pd.DataFrame, _: Interval) -> pd.DataFrame:
    trf = data.copy()
    trf[TIME_FIELD] = pd.to_datetime(trf[TIME_FIELD])
    trf = trf.sort_values(by=TIME_FIELD).set_index(TIME_FIELD)

    # Fill missing hours between the minimum and maximum timestamps.
    hours = pd.date_range(
        start=trf.index.min(),
        end=trf.index.max(),
        freq="h",
    )

    trf = trf.reindex(hours, fill_value=0)
    trf.index.name = TIME_FIELD

    return trf.reset_index()



# FEATURES -----------------------------------------------------------------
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


def lags_compute(_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Lag, rolling and EWM columns (LAG_COLS) computed from Y.
    Rows must be consecutive hours, sorted by time.
    Idempotent: it only reads Y and only (over)writes LAG_COLS.
    '''
    df = _df.copy()
    y = df[Y_NAME].astype(float)
    past = y.shift(1)                                    # windows end at the previous hour

    for lag in SHORT_LAGS:
        df[f'lag_{lag}'] = y.shift(lag)
    for d in ROLLING_DAYS:
        df[f'rolling_{d}d_mean'] = past.rolling(d * 24).mean()
        df[f'rolling_{d}d_std'] = past.rolling(d * 24).std()
    df['lag_168_diff'] = df['lag_168'] - df['lag_1']     # week-over-week change
    df['ewm_24h'] = past.ewm(span=EWM_SPAN).mean()
    return df


# EWM weights over the HISTORY_HOURS hours before an hour, oldest first (pandas ewm, adjust=True)
_EWM_ALPHA = 2 / (EWM_SPAN + 1)
_EWM_WEIGHTS = (1 - _EWM_ALPHA) ** np.arange(HISTORY_HOURS)[::-1]


def lags_at(y: np.ndarray, i: int) -> np.ndarray:
    '''
    LAG_COLS values for position i, read from y[:i] only. Same values as lags_compute gives for row i.
    Needs i >= HISTORY_HOURS.
    '''
    if i < HISTORY_HOURS:
        raise ValueError(f"lags_at: position {i} has fewer than {HISTORY_HOURS} hours before it")

    values = [y[i - lag] for lag in SHORT_LAGS]
    for d in ROLLING_DAYS:
        window = y[i - d * 24 : i]
        values += [window.mean(), window.std(ddof=1)]    # ddof=1, as pandas rolling std
    values.append(y[i - 168] - y[i - 1])                 # lag_168_diff
    past = y[i - HISTORY_HOURS : i]
    values.append((_EWM_WEIGHTS * past).sum() / _EWM_WEIGHTS.sum())     # ewm_24h
    return np.array(values, dtype=float)


def taxi_features(_df: pd.DataFrame) -> pd.DataFrame:
    '''Calendar + lag features, rows with incomplete lags removed. Used by training.'''
    df = lags_compute(calendar_features(_df))

    # separate features and target then re-concatenate
    df_features = df.drop(columns=[Y_NAME]).dropna()     # drop rows with incomplete lags
    df_target = df[[Y_NAME]].loc[df_features.index]      # keep nulls to predict
    return pd.concat([df_target, df_features], axis=1).reset_index(drop=True)



# FORECASTING --------------------------------------------------------------
def taxi_future(interval: Interval) -> pd.DataFrame:
    '''
    Placeholder rows for the hours to forecast: one row per hour of `interval`,
    with the columns and dtypes of TaxiCuratedSchema. Y holds the schema default (0) until predicted.
    '''
    schema = TaxiCuratedSchema.to_schema()

    if interval.empty:
        hours = pd.DatetimeIndex([], dtype="datetime64[ns]")
    else:
        hours = pd.date_range(
            start=pd.Timestamp(interval.lower).ceil(TIME_DELTA),
            end=pd.Timestamp(interval.upper).floor(TIME_DELTA),
            freq=TIME_DELTA,
        )
        hours = hours[[h in interval for h in hours]]      # respects open bounds and unions of intervals

    df = pd.DataFrame({TIME_FIELD: hours})
    for name, column in schema.columns.items():            # every non-time column, at its default and dtype
        if name != TIME_FIELD:
            df[name] = pd.Series(column.default, index=df.index, dtype=column.dtype.type)
    return df