
import pandas as pd 
import portion as P 
from portion import Interval 


import domain.weather as weather 
import domain.taxi as taxi 
import domain.holiday as holiday 

from common.ingestor import Ingestor, SourceConfig 
from domain.feature_engineering import exog_features, features_engineering, lags_from_end, lags_compute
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

today = pd.Timestamp.today().normalize() 


# 2. straddles the end of the stored data: stored part + fetched part
train_interval  = P.closed(pd.Timestamp("2024-01-01"), pd.Timestamp.today())   # 7 stored + 7 from the archive 

ingt = Ingestor(DEFAULT_DB, taxi_source) 
ingw = Ingestor(DEFAULT_DB, weather_source) 
ingh = Ingestor(DEFAULT_DB, holiday_source) 

dft, taxi_interval = ingt.ingest_curated() 
dfw = ingw.ingest(train_interval, block_future=True) 
dfh = ingh.ingest(train_interval, block_future=True) 

#Y = dft['Y'].values 

#print(lags_from_end(Y)) 
#print(dfw) 
#print(dfh) 

dffeat, features, target, time_field = features_engineering(train_interval, dft, dfw, dfh) 
print(dffeat) 


# # Experiment training ------------------
# def wrangle_split(dffeat:pd.DataFrame, features:list[str], target:str, time_field:str, split=None): 
#     last = dffeat[time_field].max() 
#     split = split or (last - pd.DateOffset(years=1)).normalize() 
#     trainset, testset = split_dataset(dffeat, split) 
#     return trainset, testset 

# DEFAULT_PARAMS = {
#     "max_depth": 8,
#     "learning_rate": 0.03,
#     "n_estimators": 700,
#     "subsample": 0.8,
#     "colsample_bytree": 0.7,
#     "min_child_weight": 7,
# }
# params = DEFAULT_PARAMS

# trainset, testset = wrangle_split(dffeat, features, target, time_field) 

# X = trainset[features] 
# Y = trainset[target] 

# model = XGBRegressor(params).fit(X, Y) 
