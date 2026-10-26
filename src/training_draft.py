# ingest curated data for all 3 sources 
# Sanity check on curated data, continuous data is critical for training 


# Training pipeline 
# - ingest 
# - wrangle (validation & transformation if needed) 
# - feature engineering 
# - split 

# Wrangler function , including validation for each data source, might do nothing. 
# Feature engineering on entire data. 


import pandas as pd 
import pandera.pandas as pa 
import portion as P 
from portion import Interval 
from pathlib import Path 

from sqlalchemy import column as c 
from datetime import datetime 
import sqlite3, pandas as pd 

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

import common.domain.weather as weather 
import common.domain.taxi as taxi 
import common.domain.holiday as holiday 

from common.infra.local_repository import LocalRepository 
from common.utils import schema_validations 


def taxi_wrangler(_df:pd.DataFrame) -> pd.DataFrame: 
    # normalize date 
    #return _df.copy()

    df = _df.copy() 
    df['time'] = df['date'] 
    df['hour'] = df['date'].dt.hour 
    df['month'] = df['date'].dt.month 
    df['date'] = df['date'].dt.normalize() 
    df['dayofweek'] = df['date'].dt.dayofweek 

    # compute lags and windows here ?? 
    return df 


encode = ColumnTransformer(
    [
        ("date", "passthrough", ["date"]),
        ("holiday", OneHotEncoder(drop=[""], handle_unknown="ignore", sparse_output=False, dtype=int), ["holiday"])
    ],
    remainder="passthrough",
    verbose_feature_names_out=False, 
)
encode.set_output(transform="pandas") 


def holiday_wrangler(_df:pd.DataFrame) -> pd.DataFrame: 
    # one hot-encoding 
    #return _df.copy() 
    return encode.fit_transform(_df) 


def weather_wrangler(_df:pd.DataFrame) -> pd.DataFrame: 

    return _df.copy() 



DB_PATH = Path(__file__).parent.parent / "data" / "local.db"   # tp/data/local.db 
# TABLE = "raw_weather" 

# 0. fresh start, so the counts below are deterministic 
#DB_PATH.unlink(missing_ok=True) 
repo = LocalRepository(str(DB_PATH)) 

# config 
#PreWranglingSchema = taxi.TaxiCuratedSchema 
PreWranglingSchema = holiday.HolidayCuratedSchema
#PostWranglingSchema = taxi.TaxiCuratedSchema 
wrangler:callable = holiday_wrangler 


# ingestion 
df_taxi = pd.DataFrame(repo.read(taxi.CURATED_TABLE) ) 
df_weather = pd.DataFrame(repo.read(weather.CURATED_TABLE) ) 
df_holiday = pd.DataFrame(repo.read(holiday.CURATED_TABLE) ) 

print(df_taxi) # validate for continuity, transformation if any, post-validate for continuity 
print(df_weather) # validate for continuity, transformation if any, post-validate for continuity 
print(df_holiday) # pre-validate for continuity, one hot encoding. post-validate for continuity 

data = df_holiday.copy() 

# wrangling (validation and preparation) 
invalids = schema_validations(data, PreWranglingSchema) 
if not invalids.empty: 
    raise Exception('Pre wrangling validation failure') 

trf = wrangler(data) 

print(trf) 

# merge data into a single dataset 
# feature engineering 
# split 

# train 
# store model 

# eval model 
# store eval metric 

