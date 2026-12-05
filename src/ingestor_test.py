import pandas as pd 
import portion as P 
import json

from xgboost import XGBRegressor

from common.ingestor import Ingestor
from domain.sources import TAXI_SOURCE, WEATHER_SOURCE, HOLIDAY_SOURCE
from domain.feature_engineering import (
    exog_features, features_engineering, lags_from_end, 
    lags_compute, TARGET, TIME_FIELD, 
    )
from init_db import DEFAULT_DB 
from model_func import split_dataset, eval, forecast 



# Training orchestration ----------------------------------
today = pd.Timestamp.today().normalize() 
train_interval  = P.closed(pd.Timestamp("2024-01-01"), today)   # 7 stored + 7 from the archive 

ingt = Ingestor(DEFAULT_DB, TAXI_SOURCE) 
ingw = Ingestor(DEFAULT_DB, WEATHER_SOURCE) 
ingh = Ingestor(DEFAULT_DB, HOLIDAY_SOURCE) 

dft, taxi_interval = ingt.ingest_curated() 
dfw = ingw.ingest(train_interval, block_future=True) 
dfh = ingh.ingest(train_interval, block_future=True) 


DEFAULT_PARAMS = { 
    "max_depth": 8, 
    "learning_rate": 0.03, 
    "n_estimators": 700, 
    "subsample": 0.8, 
    "colsample_bytree": 0.7, 
    "min_child_weight": 7, 
} 
params = DEFAULT_PARAMS 

# Data ingestion and feature engineering 
dffeat, features = features_engineering(train_interval, dft, dfw, dfh) 
trainset, testset = split_dataset(dffeat, TIME_FIELD) 

X = trainset[features] 
Y = trainset[TARGET] 

model = XGBRegressor(**params).fit(X, Y) 

# evaluation 
metrics = eval(model, testset, features, TIME_FIELD, TARGET) 
print(json.dumps(metrics, indent=2)) 



# Forecasting orchestration -------------------------------
#forecast missing values of taxi  

forecast_interval  = P.closed(pd.Timestamp("2024-01-01"), pd.Timestamp.today())   # 7 stored + 7 from the archive 

ingt = Ingestor(DEFAULT_DB, TAXI_SOURCE) 
ingw = Ingestor(DEFAULT_DB, WEATHER_SOURCE) 
ingh = Ingestor(DEFAULT_DB, HOLIDAY_SOURCE) 

dft, taxi_interval = ingt.ingest_curated() 
dfw = ingw.ingest(forecast_interval, block_future=True) 
dfh = ingh.ingest(forecast_interval, block_future=True) 

forecast_interval  = P.closed(taxi_interval.upper + pd.Timedelta(hours=1), pd.Timestamp.today())   # 7 stored + 7 from the archive 
X_future = exog_features(forecast_interval, dfw, dfh) 
X_future = X_future.drop(columns=[TIME_FIELD]) 
lags = lags_from_end(dft[TARGET].values) 

print(X.shape) 
print(lags.shape + X_future.shape) 

forecasted = forecast(model, lags_from_end, dft[TARGET].values, X_future.values) 
print(forecasted) 

