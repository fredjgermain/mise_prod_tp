import numpy as np
import pandas as pd 
import portion as P 
from portion import Interval 
import json
from datetime import datetime

import domain.weather as weather 
import domain.taxi as taxi 
import domain.holiday as holiday 

from common.ingestor import Ingestor, SourceConfig 
from common.source import LagFunc
from domain.feature_engineering import (
    exog_features, features_engineering, lags_from_end, 
    lags_compute, TARGET, TIME_FIELD, 
    )
from init_db import DEFAULT_DB


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import acorr_ljungbox
from xgboost import XGBRegressor

from common.ports import IRepository 
from common.utils import schema_validations, split_dataset, time_range




taxi_source:SourceConfig = SourceConfig(
    raw_table = taxi.RAW_TABLE, 
    curated_table = taxi.CURATED_TABLE, 
    time_field = taxi.TIME_FIELD, 
    time_delta = taxi.TIME_DELTA, 
    raw_schema = taxi.TaxiRawSchema, 
    curated_schema=taxi.TaxiCuratedSchema, 
    fetcher= taxi.taxi_features, 
    transformer=taxi.taxi_transformer, 
    future_fetcher= taxi.taxi_future, 
    )


weather_source:SourceConfig = SourceConfig(
    raw_table = weather.RAW_TABLE, 
    curated_table = weather.CURATED_TABLE, 
    time_field = weather.TIME_FIELD, 
    time_delta = weather.TIME_DELTA, 
    raw_schema = weather.WeatherRawSchema, 
    curated_schema=weather.WeatherCuratedSchema, 
    fetcher= weather.weather_features, 
    transformer=weather.weather_transformer, 
    future_fetcher= weather.weather_future, 
    )

holiday_source:SourceConfig = SourceConfig(
    raw_table = holiday.RAW_TABLE, 
    curated_table = holiday.CURATED_TABLE, 
    time_field = holiday.TIME_FIELD, 
    time_delta = holiday.TIME_DELTA, 
    raw_schema = holiday.HolidayRawSchema, 
    curated_schema=holiday.HolidayCuratedSchema, 
    fetcher= holiday.holiday_features, 
    transformer=holiday.holiday_transformer, 
    future_fetcher= holiday.holiday_future, 
    ) 



# training functions --------------------------------------
def wrangle_split(dffeatured:pd.DataFrame, time_field:str, split:datetime=None): 
    last = dffeatured[time_field].max() 
    split = split or (last - pd.DateOffset(years=1)).normalize() # by default split at -1 year
    
    trainset = dffeatured[dffeatured['time'] < split].copy() 
    testset = dffeatured[dffeatured['time'] >= split].copy() 
    return trainset, testset 


def eval(model:XGBRegressor, testset:pd.DataFrame, features:list[str], time_field:str = 'time', target:str = 'Y', pred:str = 'Y_pred', boxlag:int = 24) -> dict: 
    predicted = testset[[time_field, target]].copy()
    predicted[pred] = model.predict(testset[features])
    residuals = predicted[target] - predicted[pred]

    mae = mean_absolute_error(predicted[target], predicted[pred])
    rmse = np.sqrt(mean_squared_error(predicted[target], predicted[pred]))
    mean_y = predicted[target].mean()
    metrics = {
        "n": len(predicted),
        "mae": float(mae),
        "rmse": float(rmse),
        # Scaled by mean demand, so the error stays comparable as ridership drifts.
        "mae_pct": float(mae / mean_y),
        "rmse_pct": float(rmse / mean_y),
        "r2": float(r2_score(predicted[target], predicted[pred])),
        "residual_mean": float(residuals.mean()),
        "residual_std": float(residuals.std()),
        "residual_min": float(residuals.min()),
        "residual_max": float(residuals.max()),
    }

    # Autocorrelation left in the residuals means predictable structure the model missed.
    if len(residuals) > boxlag:
        lb = acorr_ljungbox(residuals, lags=[boxlag], return_df=True)
        metrics[f"ljung_box_p_lag{boxlag}"] = float(lb["lb_pvalue"].iloc[0])
    return metrics


# Training orchestration ----------------------------------
#def train():
print('training')
today = pd.Timestamp.today().normalize() 
train_interval  = P.closed(pd.Timestamp("2024-01-01"), today)   # 7 stored + 7 from the archive 

ingt = Ingestor(DEFAULT_DB, taxi_source) 
ingw = Ingestor(DEFAULT_DB, weather_source) 
ingh = Ingestor(DEFAULT_DB, holiday_source) 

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
trainset, testset = wrangle_split(dffeat, TIME_FIELD) 

X = trainset[features] 
Y = trainset[TARGET] 

model = XGBRegressor(**params).fit(X, Y) 

# evaluation 
#metrics = eval(model, testset, features, TIME_FIELD, TARGET) 
#print(json.dumps(metrics, indent=2)) 

print('done training')
#return model

#model = train()


# Forecasting functions -----------------------------------
def forecast(model:XGBRegressor, lag_func:LagFunc, Y_past:np.ndarray, X_future:np.ndarray) -> np.ndarray: # returns predicted values 
    forecasted = np.array([]) 
    a = len(forecasted) 
    while a < len(X_future): 
        a = len(forecasted) 
        _lags = lag_func( np.append(Y_past, forecasted) ) 
        b = min(a + len(_lags), len(X_future)) 
        if a < len(X_future): 
            _X_future = X_future[a:b] 
            _X_lagged = np.hstack((_lags, _X_future)) 
            y_pred = model.predict(_X_lagged) 

            forecasted = np.append(forecasted, y_pred) 
    return forecasted 


# Forecasting orchestration -------------------------------
#forecast missing values of taxi  

forecast_interval  = P.closed(pd.Timestamp("2024-01-01"), pd.Timestamp.today())   # 7 stored + 7 from the archive 

ingt = Ingestor(DEFAULT_DB, taxi_source) 
ingw = Ingestor(DEFAULT_DB, weather_source) 
ingh = Ingestor(DEFAULT_DB, holiday_source) 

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





