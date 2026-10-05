import requests 
import pandas as pd 

from datetime import datetime 
from dataclasses import dataclass 


# ENTITY ----------------------------------------------------------------------
@dataclass 
class TaxiEntity: 
    pass 



# FETCHER ---------------------------------------------------------------------
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Removes leading/trailing whitespace, lowercase, replace whitespaces with '_' """
    df = df.copy()
    df.columns = (
      df.columns
      .str.strip()                 # remove leading/trailing whitespace
      .str.lower()                 # lowercase
      .str.replace(r"\s+", "_", regex=True)  # replace whitespace with "_"
    )
    return df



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

# VALIDATOR -------------------------------------------------------------------

