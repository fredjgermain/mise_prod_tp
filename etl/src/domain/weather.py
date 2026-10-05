import requests 
import pandas as pd 

from datetime import datetime 
from dataclasses import dataclass 



# ENTITY ----------------------------------------------------------------------
@dataclass 
class WeatherEntity: 
    pass 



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
    return df.sort_values(by='date') 



# TRANSFORMER -----------------------------------------------------------------

# VALIDATOR -------------------------------------------------------------------

