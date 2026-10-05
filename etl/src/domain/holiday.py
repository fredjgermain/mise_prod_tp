import pandas as pd 
import time 

from datetime import datetime
from dataclasses import dataclass

import re 
import holidays 

# ENTITY ----------------------------------------------------------------------
@dataclass 
class HolidayEntity: 
    pass 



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

# VALIDATOR -------------------------------------------------------------------

