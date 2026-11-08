import pandas as pd 
import numpy as np 
from pathlib import Path 

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import acorr_ljungbox

from xgboost import XGBRegressor 

import common.domain.weather as weather 
import common.domain.taxi as taxi 
import common.domain.holiday as holiday 
from common.utils import split_dataset, schema_validations 

from common.infra.local_repository import LocalRepository 


DB_PATH = Path(__file__).parent.parent / "data" / "local.db"   # tp/data/local.db 
# TABLE = "raw_weather" 

# 0. fresh start, so the counts below are deterministic 
#DB_PATH.unlink(missing_ok=True) 
repo = LocalRepository(str(DB_PATH)) 


# CONFIG 
taxi_config = (
    taxi.CURATED_TABLE, 
    taxi.TaxiCuratedSchema, 
    taxi.taxi_features
)

weather_config = (
    weather.CURATED_TABLE, 
    weather.WeatherCuratedSchema, 
    weather.weather_features, 
)

holiday_config = (
    holiday.CURATED_TABLE, 
    holiday.HolidayCuratedSchema, 
    holiday.holiday_features, 
)


# feature engineering of all 3 sources 
featured = pd.DataFrame() 
for source, schema, wrangler in [taxi_config, weather_config, holiday_config]: 
    # ingest 
    df = pd.DataFrame(repo.read(source)) 
    invalids = schema_validations(df, schema) 
    if not invalids.empty: 
        raise Exception('Pre wrangling validation failure') 

    # merge on normalized "date": taxi, weather, holiday
    if featured.empty:
        featured = wrangler(df)
    else:
        featured = pd.merge(featured, wrangler(df), on='date', how='left') 


# split 1 year before the end of the dataset. (testset contains 1 year of datapoints) 
last = featured["date"].max() 
SPLIT_TIME = (last - pd.DateOffset(years=1)).normalize()    # midnight, one year before the end 
train, test = split_dataset(featured, SPLIT_TIME) 

LJUNG_BOX_LAG = 24  # a day of hourly residuals: catches leftover daily seasonality

# train 
DEFAULT_PARAMS = {
    "max_depth": 8,
    "learning_rate": 0.03,
    "n_estimators": 700,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 7,
}

target = 'Y' 
pred = 'Y_pred'
time = 'time' 
features = [c for c in train.columns if c not in [target, time, 'date']] 

model_params = DEFAULT_PARAMS 
model = XGBRegressor(**model_params) 
model.fit(train[features], train[target]) 

# store model 


# eval model 
# store eval metric 
predicted = test[[time, target]].copy() 
predicted[pred] = model.predict(test[features]) 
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


print(f'mae {mae}') 
print(f'rmse {rmse}') 
print(f'mean_y {mean_y}') 
print(f'metrics {metrics}') 

# Autocorrelation left in the residuals means predictable structure the model missed.
if len(residuals) > LJUNG_BOX_LAG:
    lb = acorr_ljungbox(residuals, lags=[LJUNG_BOX_LAG], return_df=True)
    metrics["ljung_box_p_lag24"] = float(lb["lb_pvalue"].iloc[0])
