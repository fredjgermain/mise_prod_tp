import pandas as pd 

import re 
import holidays 

# For schema validation 
import pandera.pandas as pa
from pandera.typing import Series


# SCHEMA ----------------------------------------------------------------------
class HolidayEntity(pa.DataFrameModel): 
    # date (daily): should always be unique 
    date: Series[pa.DateTime] = pa.Field(unique=True) 

    # holiday name 
    holiday: Series[str] 


TIME_FIELD = 'date' 
TIME_DELTA = '1D' 



# FETCHER ---------------------------------------------------------------------  
def clean_string(text:str):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', '_', text)
    text = text.strip('_')
    return text

def holiday_fetch_realized(years_of_interest:list) -> pd.DataFrame: 

    us_holidays = holidays.US(years=years_of_interest) 

    new_year_eve = { f"{y}-12-31":"New Year's Eve" for y in years_of_interest} 
    us_holidays.update(new_year_eve) # add new year eve for each year of interest 
    df = pd.DataFrame({'date':us_holidays.keys(), 'holiday':us_holidays.values()}) 
    df['date'] = pd.to_datetime(df['date']).dt.normalize() 
    df['holiday'] = [ clean_string(v) for v in df['holiday'].values] 
    
    df = df.sort_values(by='date').reset_index(drop=True) 
    return df 



# TRANSFORMER -----------------------------------------------------------------

def holiday_transformer(data:pd.DataFrame) -> pd.DataFrame: 
    trf = data.copy() 
    trf = trf.sort_values(by=TIME_FIELD) 

    # one-hot encode per day. 
    # data must have the requested interval. 
    # then dates with no holiday should have 0 instead of null. 
    return trf 

# VALIDATOR -------------------------------------------------------------------

