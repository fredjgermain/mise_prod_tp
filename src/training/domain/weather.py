# import pandas as pd 

# import common.domain.weather as weather 



# def weather_features(_df:pd.DataFrame) -> pd.DataFrame: 
#     # convert bool columns to 0-1
#     df = _df.copy() 
#     bool_cols = df.select_dtypes(include='bool').columns 
#     df[bool_cols] = df[bool_cols].astype(int) 
#     return df 

# # config 
# weather_config = (
#     weather.CURATED_TABLE, 
#     weather.WeatherCuratedSchema, 
#     weather_features, 
# )
