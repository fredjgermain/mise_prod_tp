import pandas as pd 
import requests 
from datetime import datetime 
from portion import Interval

# For schema validation 
import pandera.pandas as pa
from pandera.typing import Series




# TIME FIELDS -----------------------------------------------------------------
TIME_FIELD = 'date' 
TIME_DELTA = '1D' 

RAW_TABLE = 'raw_weather' 
CURATED_TABLE = 'curated_weather' 
PIPELINE_NAME = 'weather_pipeline' 



# SCHEMA ----------------------------------------------------------------------

# For pre transformation validations
class WeatherRawSchema(pa.DataFrameModel):
    # date (daily): should always be unique 
    date: Series[pa.DateTime] = pa.Field(unique=True) 

    # date: Series[pa.DateTime] = pa.Field( 
    #     unique=True, 
    #     nullable=False, 
    #     metadata={"primary_key": True, 'time_delta':'1D'}, 
    # ) 
    
    # float: 0+, default to 0 if missing 
    prcp: Series[float] = pa.Field(ge=0, default=0) 
    snow: Series[float] = pa.Field(ge=0, default=0) 
    wind: Series[float] = pa.Field(ge=0, default=0) 

    # temperature: [200, 100] exclude possible abherant values 
    # there should be no missing values, but if there was could simply interpolate missing values 
    tmax: Series[float] = pa.Field(lt=200) # C* 
    tmin: Series[float] = pa.Field(ge=-100) # C* 

    # flags: no missing flag, default to False if missing 
    fog: Series[bool] = pa.Field(default=False) 

    heavy_fog: Series[bool] = pa.Field(default=False) 
    thunder: Series[bool] = pa.Field(default=False) 
    icy_rain: Series[bool] = pa.Field(default=False) 
    haze: Series[bool] = pa.Field(default=False) 


    # Dataframe wise validation -----------
    @pa.dataframe_check
    def dates_sorted(cls, df: pd.DataFrame) -> bool:
        return df[TIME_FIELD].is_monotonic_increasing


# For post transformation validations
class WeatherCuratedSchema(pa.DataFrameModel): 
    # date (daily): should always be unique 
    date: Series[pa.DateTime] = pa.Field(unique=True) 

    # float: 0+, default to 0 if missing 
    prcp: Series[float] = pa.Field(ge=0, default=0) 
    snow: Series[float] = pa.Field(ge=0, default=0) 
    wind: Series[float] = pa.Field(ge=0, default=0) 

    # temperature: [200, 100] exclude possible abherant values 
    # there should be no missing values, but if there was could simply interpolate missing values 
    tmax: Series[float] = pa.Field(lt=200) # C* 
    tmin: Series[float] = pa.Field(ge=-100) # C* 

    # flags: no missing flag, default to False if missing 
    fog: Series[bool] = pa.Field(default=False) 

    heavy_fog: Series[bool] = pa.Field(default=False) 
    thunder: Series[bool] = pa.Field(default=False) 
    icy_rain: Series[bool] = pa.Field(default=False) 
    haze: Series[bool] = pa.Field(default=False) 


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
            freq="D",
        )
        return df[TIME_FIELD].is_unique and pd.DatetimeIndex(df[TIME_FIELD]).equals(expected)



# FETCHER ---------------------------------------------------------------------
COORDS: dict = {"latitude": 40.71, "longitude": -74.01}
FETCH_COLUMNS: list = [
        "precipitation_sum", "snowfall_sum", "temperature_2m_max",
        "windspeed_10m_mean", "temperature_2m_min", "weathercode"]
FORECAST_MAX_DAYS = 16      # Open-Meteo limit, today included


def weather_fetcher(interval:Interval) -> pd.DataFrame:
    # limit interval between min 2022-01-01 and today
    return pd.concat([
        weather_fetch_realized(
            start=pd.Timestamp(i.lower).strftime("%Y-%m-%d"),
            end=pd.Timestamp(i.upper).strftime("%Y-%m-%d") 
        ) for i in interval])


def weather_fetch_realized(start:str=None, end:str=None) -> pd.DataFrame:     
    res = requests.get("https://archive-api.open-meteo.com/v1/archive", params={ 
        **COORDS, 
        "start_date": start or "2022-01-01", 
        "end_date": end or datetime.now().strftime("%Y-%m-%d"), 
        "daily": FETCH_COLUMNS, 
    }) 
    data = res.json() 
    return weather_wrangle( pd.DataFrame(data["daily"]) ) # minor transformation


def weather_fetch_forecast(forecast_days:int, past_days:int=0) -> pd.DataFrame: 
    res = requests.get("https://api.open-meteo.com/v1/forecast", params={ 
        **COORDS, 
        "daily": FETCH_COLUMNS, 
        "forecast_days": forecast_days, 
        "past_days": past_days, 
        "timezone": "America/New_York",     # days start at local midnight, so "today" is local today
    }) 
    data = res.json() 
    return weather_wrangle( pd.DataFrame(data["daily"]) )

# def weather_fetch_forecast(forecast_days:int, past_days:int=0) -> pd.DataFrame: 
#       res = requests.get("https://api.open-meteo.com/v1/forecast", params={ 
#         **COORDS, 
#         "daily": FETCH_COLUMNS, 
#         "forecast_days": forecast_days, 
#         "past_days": past_days, 
#       }) 
#       data = res.json() 
#       return weather_wrangle( pd.DataFrame(data["daily"]) ) # minor transformation


def weather_wrangle(df:pd.DataFrame) -> pd.DataFrame: 
    def weathercode_to_flags(code): 
        return {
            'fog':       int(code in [45, 48]),
            'heavy_fog': int(code == 48),
            'thunder':   int(code in [95, 96, 99]),
            'icy_rain':  int(code in [51, 53, 55]),
            'hail':      int(code in [96, 99]),
            'glaze':     int(code in [56, 57]),  # freezing drizzle 
            'haze':      0 # no forecasted values for haze 
        }
    
    rename_map = { 
    'windspeed_10m_mean':'wind', 
    "temperature_2m_max":'tmax', 
    'temperature_2m_min':'tmin', 
    "precipitation_sum":'prcp', 
    "snowfall_sum":'snow', 
    'time':'date', 
    }
    
    df_flags = pd.DataFrame(df["weathercode"].apply(weathercode_to_flags).tolist()) 
    
    df = pd.concat([df, df_flags], axis=1) 
    df = df.drop(columns=["weathercode"]) 
    df = df.rename(columns=rename_map) 
    df['date'] = pd.to_datetime(df['date']).dt.normalize() 
    
    # ! Regroup icy_rain, hail, glaze 
    df["icy_rain"] = ((df[["icy_rain", "hail", 'glaze']] == 1).any(axis=1)).astype(int) 
    df = df.drop(columns=["hail", 'glaze']) 

    flags = [
        name for name, col in WeatherRawSchema.to_schema().columns.items()
        if str(col.dtype) == "bool" 
    ]
    df[flags] = df[flags].astype(bool) 
    return df.sort_values(by='date') 



# TRANSFORMER -----------------------------------------------------------------
def weather_transformer(data:pd.DataFrame, _:Interval) -> pd.DataFrame: 
    trf = data.copy()
    trf[TIME_FIELD] = pd.to_datetime(trf[TIME_FIELD])
    trf = trf.sort_values(by=TIME_FIELD).set_index(TIME_FIELD)
    dtypes = trf.dtypes                      # bool flags stay bool

    days = pd.date_range(start=trf.index.min(), end=trf.index.max(), freq="D")
    trf = trf.reindex(days, fill_value=0).astype(dtypes)     # 0 -> False for the flags
    trf.index.name = TIME_FIELD
    return trf.reset_index()


# def weather_transformer(data:pd.DataFrame, _:Interval) -> pd.DataFrame: 
#     trf = data.copy()
#     trf[TIME_FIELD] = pd.to_datetime(trf[TIME_FIELD])
#     trf = trf.sort_values(by=TIME_FIELD).set_index(TIME_FIELD)

#     # Fill missing hours between the minimum and maximum timestamps.
#     hours = pd.date_range(
#         start=trf.index.min(),
#         end=trf.index.max(),
#         freq="D",
#     )

#     trf = trf.reindex(hours, fill_value=0)
#     trf.index.name = TIME_FIELD

#     return trf.reset_index()



# FEATURES -------------------------------------------------------------------
def weather_features(_df:pd.DataFrame) -> pd.DataFrame: 
    # convert bool columns to 0-1
    df = _df.copy() 
    bool_cols = df.select_dtypes(include='bool').columns 
    df[bool_cols] = df[bool_cols].astype(int) 
    return df 


# FORECAST --------------------------------------------------------------------
def weather_future(interval:Interval) -> pd.DataFrame: 
    ''' 
    Return either realized or forecasted weather values for a given interval. 
    Past days come from the archive, as far as it has data (it lags a few days 
    behind today). Every later day, today included, comes from the forecast. 
    ''' 
    if interval.empty:
        return pd.DataFrame()

    start = pd.Timestamp(interval.lower).normalize()
    end = pd.Timestamp(interval.upper).normalize()
    today = pd.Timestamp.today().normalize()

    if end >= today + pd.Timedelta(days=FORECAST_MAX_DAYS):
        raise ValueError(
            f"Forecast only reaches {FORECAST_MAX_DAYS - 1} days ahead; interval ends {end.date()}")

    frames = []

    # 1. Realized: archive up to yesterday, keeping only the days it has data for
    last_realized = start - pd.Timedelta(days=1)
    if start < today:
        realized = weather_fetch_realized(
            start=start.strftime("%Y-%m-%d"),
            end=min(end, today - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        ).dropna()                                  # unavailable recent days come back as nulls
        if not realized.empty:
            frames.append(realized)
            last_realized = realized[TIME_FIELD].max()

    # 2. Forecast: every day after the last realized one
    first_missing = last_realized + pd.Timedelta(days=1)
    if first_missing <= end:
        forecast = weather_fetch_forecast(
            forecast_days=max((end - today).days + 1, 1),
            past_days=max((today - first_missing).days, 0),
        )
        frames.append(forecast[forecast[TIME_FIELD] >= first_missing])

    df = pd.concat(frames, ignore_index=True)
    in_interval = df[TIME_FIELD].apply(lambda d: d in interval)
    return df[in_interval].sort_values(TIME_FIELD).reset_index(drop=True)