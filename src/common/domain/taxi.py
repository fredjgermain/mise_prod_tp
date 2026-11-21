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
TIME_FIELD = 'date' 
TIME_DELTA = '1h' 

RAW_TABLE = 'raw_taxi' 
CURATED_TABLE = 'curated_taxi' 
PIPELINE_NAME = 'taxi_pipeline' 


# SCHEMA ----------------------------------------------------------------------
class TaxiRawSchema(pa.DataFrameModel): 
  # date (hourly): should always be unique 
  date: Series[pa.DateTime] = pa.Field(unique=True) 

  # Y:aggregate taxi demand. 
  Y: Series[int] = pa.Field(ge=0, default=0) # 0+ 


  # Dataframe wise validation -----------
  @pa.dataframe_check
  def dates_sorted(cls, df: pd.DataFrame) -> bool:
    return df[TIME_FIELD].is_monotonic_increasing



class TaxiCuratedSchema(pa.DataFrameModel): 
  # date (hourly): should always be unique 
  date: Series[pa.DateTime] = pa.Field(unique=True) 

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

    in_interval = df['date'].apply(lambda d: d in interval)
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
    rename_map = { 'lpep_pickup_datetime':'date' } 
    
    # ! Rename and reduce 
    #rename_map = { o:n for o,n in RENAME_MAP.items() if o in list(df.columns)} 
    df = normalize_columns(df.rename(columns=rename_map)) 
    df = df[['date']] 
    
    # ! mismatching pickup_datetime 
    outside = (df['date'].dt.year != year) | (df['date'].dt.month != month) 
    df = df[~outside] 
    
    # ! groupby hour 
    df['ds'] = df['date'].dt.floor('h') 
    target = df.groupby('ds').size().rename('Y').to_dict() 
    df = pd.DataFrame({'date':list(target.keys()), 'Y':list(target.values())}) 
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
def taxi_features(_df:pd.DataFrame) -> pd.DataFrame: 
    # normalize date 
    Y_name = 'Y'

    df = _df.copy() 
    df['time'] = df['date'] 
    df['hour'] = df['date'].dt.hour 
    df['month'] = df['date'].dt.month 
    df['date'] = df['date'].dt.normalize() 
    df['dayofweek'] = df['date'].dt.day_of_week 

    # Time features (keep these)
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['is_rush_morning'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
    df['is_rush_evening'] = ((df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # compute lags and windows here ?? 
    # Core lags ONLY (don't add 4,5,7,8,9)
    for lag in [1, 2, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168]:
        df[f'lag_{lag}'] = df[Y_name].shift(lag)
    
    # Fewer rolling windows (pick the best performers)
    # Add day-of-week rolling features
    for window in [7, 14]:  # 7 days, 14 days in hours
        window_hours = window * 24
        df[f'rolling_{window}d_mean'] = df[Y_name].shift(1).rolling(window_hours).mean()
        df[f'rolling_{window}d_std'] = df[Y_name].shift(1).rolling(window_hours).std()

    # Explicitly encode "same hour last week"
    df['lag_168_diff'] = df['lag_168'] - df['lag_1']  # Week-over-week change

    # Just one EWM
    df['ewm_24h'] = df[Y_name].shift(1).ewm(span=24).mean()

    # Encode categoricals over fixed category sets, so the columns do not depend on which
    # values the frame happens to contain. Without this, a short forecast window covering only
    # June drops month_6 as the reference category and emits no month column at all — leaving
    # every month dummy at 0, which the model reads as January. Training data spans every
    # category, so this changes nothing there; it only matters for forecasting.
    df['month'] = pd.Categorical(df['month'], categories=range(1, 13))
    df['hour'] = pd.Categorical(df['hour'], categories=range(24))
    df['dayofweek'] = pd.Categorical(df['dayofweek'], categories=range(7))

    df = pd.get_dummies(df, columns=['month'], drop_first=True, dtype=int)
    df = pd.get_dummies(df, columns=['hour'], drop_first=True, dtype=int)
    df = pd.get_dummies(df, columns=['dayofweek'], drop_first=True, dtype=int)
    
    #separate features and target then re-concatenate 
    df_features = df.drop(columns=[Y_name]).dropna() # drop null features 
    df_target = df[[Y_name]].loc[df_features.index] # keep nulls to predict 
    df = pd.concat([df_target, df_features], axis=1).reset_index(drop=True) 
    return df



# FORECASTING --------------------------------------------------------------
LAG_LENGTH = 168 

def taxi_future(interval: Interval) -> pd.DataFrame:
    '''
    Placeholder rows for the hours to forecast: one row per hour of `interval`,
    with the columns and dtypes of TaxiCuratedSchema. Y holds the schema default (0) until predicted.
    '''
    schema = TaxiCuratedSchema.to_schema()

    print(interval)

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


