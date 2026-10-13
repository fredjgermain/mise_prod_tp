import requests 
import pandas as pd 
from datetime import datetime 

# For schema validation 
import pandera.pandas as pa
from pandera.typing import Series

from .utils import (
    find_discontinuity, DiscontinuityError , DuplicateError, InvalidValueError )



# SCHEMA ----------------------------------------------------------------------
class WeatherSchema(pa.DataFrameModel): 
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
        return df["date"].is_monotonic_increasing

    # useable for continuity, output is FIXABLE post-hoc. 
    @pa.dataframe_check
    def dates_continuous(cls, df: pd.DataFrame) -> bool:
        expected = pd.date_range(
            start=df["date"].min(),
            end=df["date"].max(),
            freq="D",
        )
        return df["date"].is_unique and pd.DatetimeIndex(df["date"]).equals(expected)



TIME_FIELD = 'date' 
TIME_DELTA = '1D' 

WEATHER_SCHEMA = {
    "date": "datetime64[us]",
    "prcp": "float64",
    "snow": "float64",
    "tmax": "float64",
    "wind": "float64",
    "tmin": "float64",
    "fog": "int64", # bool ?
    "heavy_fog": "int64", # bool ?
    "thunder": "int64", # bool ?
    "icy_rain": "int64", # bool ?
    "haze": "int64", # bool ?
}


WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Drizzle: light",
    53: "Drizzle: moderate",
    55: "Drizzle: dense",
    56: "Freezing drizzle: light",
    57: "Freezing drizzle: dense",
    61: "Rain: slight",
    63: "Rain: moderate",
    65: "Rain: heavy",
    66: "Freezing rain: light",
    67: "Freezing rain: heavy",
    71: "Snowfall: slight",
    73: "Snowfall: moderate",
    75: "Snowfall: heavy",
    77: "Snow grains",
    80: "Rain showers: slight",
    81: "Rain showers: moderate",
    82: "Rain showers: violent",
    85: "Snow showers: slight",
    86: "Snow showers: heavy",
    95: "Thunderstorm: slight or moderate",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}



# FETCHER ---------------------------------------------------------------------
def weather_fetch_realized(start:str=None, end:str=None) -> pd.DataFrame: 
    coords: dict = {"latitude": 40.71, "longitude": -74.01}

    fetch_columns: list = [
        "precipitation_sum", "snowfall_sum", "temperature_2m_max",
        "windspeed_10m_mean", "temperature_2m_min", "weathercode"]
    
    res = requests.get("https://archive-api.open-meteo.com/v1/archive", params={ 
        **coords, 
        "start_date": start or "2022-01-01", 
        "end_date": end or datetime.now().strftime("%Y-%m-%d"), 
        "daily": fetch_columns, 
    }) 
    data = res.json() 
    return weather_wrangle( pd.DataFrame(data["daily"]) ) # minor transformation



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
        name for name, col in WeatherSchema.to_schema().columns.items()
        if str(col.dtype) == "bool"
    ]
    df[flags] = df[flags].astype(bool)
    return df.sort_values(by='date') 



# TRANSFORMER -----------------------------------------------------------------
def weather_transformer(data:pd.DataFrame) -> pd.DataFrame: 
    # guaranty sorting by 
    trf = data.copy() 
    trf = trf.sort_values(by=TIME_FIELD) 

    # there should not be duplicates in the first place 
    # there should not be any gaps in time 
    return trf 


# VALIDATOR -------------------------------------------------------------------
def continuity_validation(data, TIME_FIELD, TIME_DELTA):
    pass

def schema_validation(data, WEATHER_SCHEMA):
    pass 


def pre_validation(data:pd.DataFrame) -> pd.DataFrame:
    schema_errors = schema_validation(data, WEATHER_SCHEMA) 
    discontinuity_errors = continuity_validation(data, TIME_FIELD, TIME_DELTA) 
    df_errors = pd.concat([schema_errors, discontinuity_errors]) 

    # index   column      check           error_type 
    # 0       <name>      <check_msg>     <error type name>  

    # replace index with payload/row from data. 

    # payload   column      check           error_type 
    # {...}     <name>      <check_msg>     <error type name> 




WEATHER_VALIDATIONS = { 
    InvalidValueError: lambda df:df['prcp'] < 0, 
}

# def weather_pre_validation(data:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]: 
#     valid, invalid = data.copy(), pd.DataFrame() 

#     # find duplicates 
#     dup = valid.duplicated(subset=[TIME_FIELD], keep=False) 
#     valid, invalid = valid[~dup], valid[dup] 
    
#     return valid, invalid


# def weather_post_validation(data:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:  
#     valid, invalid = data.copy(), pd.DataFrame() 

#     # find duplicates 
#     dup = valid.duplicated(subset=[TIME_FIELD], keep=False) 
#     valid, invalid_duplicates = valid[~dup], valid[dup] 
#     invalid_duplicates['error'] = DuplicateError() 
    
#     # find discontinuity 
#     discontinuity = find_discontinuity(valid[TIME_FIELD], freq=TIME_DELTA) 
#     invalid_discontinuity = pd.DataFrame(discontinuity) 
#     invalid_discontinuity['error'] = DiscontinuityError() 

#     return valid, 



