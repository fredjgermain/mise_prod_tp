import joblib                                   # installed with scikit-learn
import pandas as pd
from pathlib import Path
import portion as P 
from portion import Interval 
import tyro

from xgboost import XGBRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from common.features import load_featured
import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday
from common.infra.local_repository import LocalRepository
from common.utils import schema_validations
from init_db import DEFAULT_DB 

a = "2026-09-30" 
b = "2026-10-10" 


interval = P.closed( 
    pd.Timestamp(a), 
    pd.Timestamp(b), 
) 


MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.joblib"    # same path as training's MODEL_OUTPUT
TIME = "time"

# load model 
saved = joblib.load(MODEL_PATH)       # {"model", "features", "params", "split_time"}
model:XGBRegressor = saved["model"]                # a fitted XGBRegressor
features = saved["features"]          # the feature columns, in training order


# get historical data for 
repo = LocalRepository(str(DEFAULT_DB))
curated = pd.DataFrame(repo.read(taxi.CURATED_TABLE))
curated[taxi.TIME_FIELD] = pd.to_datetime(curated[taxi.TIME_FIELD])
curated = curated.sort_values(taxi.TIME_FIELD).reset_index(drop=True)      # SQL order isn't guaranteed

# get the last time point
last = curated[taxi.TIME_FIELD].max()

# placeholders from the hour after `last` up to the end of the requested interval
future_interval = P.openclosed(last, pd.Timestamp(interval.upper))         # excludes `last` itself
placeholders = taxi.taxi_forecast(future_interval)
if placeholders.empty:
    raise ValueError(f"nothing to forecast: interval ends at {interval.upper}, data already reaches {last}")

# history + placeholders, then features over the continuous series
completed = pd.concat([curated, placeholders], ignore_index=True)
invalids = schema_validations(completed, taxi.TaxiCuratedSchema)
if not invalids.empty:
    print(invalids)
    raise ValueError(f"taxi: validation failed ({len(invalids)} failure(s))")

tdf = taxi.taxi_features(completed)
is_future = tdf["time"] > last          # rows to predict
print(tdf)



def fetch_forecast(interval:Interval): 
    sources = [ 
        (weather.weather_forecast, weather.weather_transformer, weather.WeatherCuratedSchema, weather.weather_features), 
        (holiday.holiday_forecast, holiday.holiday_transformer, holiday.HolidayCuratedSchema, holiday.holiday_features)
        #(taxi.taxi_forecast, taxi.taxi_transformer, taxi.TaxiCuratedSchema, taxi.taxi_features), 
        ] 

    futures = pd.DataFrame()
    for fetch, transformer, schema, features in sources:
        df:pd.DataFrame = fetch(interval)
        df = df.sort_values("date").reset_index(drop=True) # SQL cannot guarantee sorting 

        trf = transformer(df, interval) 
        invalids = schema_validations(trf, schema) 
        if not invalids.empty: 
            raise ValueError(f"pre-wrangling validation failed ({len(invalids)} failure(s))")

        # Applies features engineering here 
        futures = features(trf) if futures.empty else pd.merge(futures, features(trf), on="date", how="left") 
    return futures

futures = fetch_forecast(interval) 


df = pd.merge(tdf, futures, on='date', how='outer') 
print(df) 


WINDOW = 14 * 24 + 1        # longest feature window: rolling_14d on Y.shift(1)


def predict_recursive(model: XGBRegressor, completed: pd.DataFrame, exog: pd.DataFrame,
                      features: list[str], last: pd.Timestamp) -> pd.DataFrame:
    '''
    completed: curated history + placeholders (date, Y), continuous and hourly.
    exog: weather + holiday features, one row per "date" (day), covering every future day.
    Each future hour is predicted from the hours before it, predictions included.
    '''
    series = completed.copy()
    for i in series.index[series[taxi.TIME_FIELD] > last]:
        print(i)
        window = series.iloc[i - WINDOW : i + 1]                 # the history row i needs, plus row i
        row = taxi.taxi_features(window).tail(1)                 # features of row i only
        row = row.merge(exog, on="date", how="left")
        X = row.reindex(columns=features, fill_value=0)          # training columns, in training order
        series.loc[i, "Y"] = max(0, round(float(model.predict(X)[0])))     # schema: int >= 0
    return series[series[taxi.TIME_FIELD] > last].reset_index(drop=True)


exog = fetch_forecast(future_interval)          # the whole gap, not just `interval`
predicted = predict_recursive(model, completed, exog, features, last)
result = predicted[predicted[taxi.TIME_FIELD] >= interval.lower]
print(result)



# cutoff = pd.Timestamp("2026-08-31 23:00")                 # pretend the data stops here
# history = curated[curated["date"] <= cutoff]
# actual = curated[curated["date"] > cutoff]

# backtest_interval = P.openclosed(cutoff, actual["date"].max())
# placeholders = taxi.taxi_forecast(backtest_interval)
# completed = pd.concat([history, placeholders], ignore_index=True)

# exog = fetch_forecast(backtest_interval)
# predicted = predict_recursive(model, completed, exog, features, cutoff)

# compared = actual[["date", "Y"]].merge(predicted[["date", "Y"]], on="date", suffixes=("", "_pred"))
# print("recursive MAE:", mean_absolute_error(compared["Y"], compared["Y_pred"]),
#       "R2:", r2_score(compared["Y"], compared["Y_pred"]))


#X = future.reindex(columns=features, fill_value=0)    # same columns, same order; missing ones (e.g. holidays) set to 0
#future["Y_pred"] = model.predict(X)

# get the all source ready for 
