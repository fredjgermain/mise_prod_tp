import pandas as pd 
import numpy as np 
import portion as P 
from pathlib import Path 

import common.domain.weather as weather 
import common.domain.taxi as taxi 
import common.domain.holiday as holiday 
from common.utils import split, schema_validations 

from common.infra.local_repository import LocalRepository 


a = "2026-08-05" 
b = "2026-08-12" 


interval = P.closed( 
    pd.Timestamp(a), 
    pd.Timestamp(b), 
) 

interval = P.closed( 
    pd.Timestamp(a), 
    pd.Timestamp(b), 
) 


DB_PATH = Path(__file__).parent.parent / "data" / "local.db"   # tp/data/local.db 
# TABLE = "raw_weather" 

# 0. fresh start, so the counts below are deterministic 
#DB_PATH.unlink(missing_ok=True) 
repo = LocalRepository(str(DB_PATH)) 


taxi_config = (
    taxi.CURATED_TABLE, 
    taxi.TaxiCuratedSchema, 
    taxi.taxi_features, 
    taxi.taxi_forecast, 
)

weather_config = (
    weather.CURATED_TABLE, 
    weather.WeatherCuratedSchema, 
    weather.weather_features, 
    weather.weather_forecast, 
)

holiday_config = ( 
    holiday.CURATED_TABLE, 
    holiday.HolidayCuratedSchema, 
    holiday.holiday_features, 
    holiday.holiday_forecast 
)


# feature engineering of all 3 sources 
forecasted = pd.DataFrame() 
featured = pd.DataFrame() 
for source, schema, wrangler, forecaster in [taxi_config, weather_config, holiday_config]: 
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


# Forecasting methods return data ready for features engineering. 


# !! From the featured dataset keep the last required rows to compute future lags. 
LAG_LEN = taxi.LAG_LENGTH 
lags = pd.to_datetime(featured['time']) 
cutoff =  lags.max() - pd.Timedelta(hours=LAG_LEN) 
lags = featured[lags > cutoff] 

print(featured) 


tx = pd.DataFrame(repo.read(taxi.CURATED_TABLE)) 
wh = pd.DataFrame(repo.read(weather.CURATED_TABLE)) 
hd = pd.DataFrame(repo.read(holiday.CURATED_TABLE)) 

print(tx) 
print(wh) 
print(hd) 


