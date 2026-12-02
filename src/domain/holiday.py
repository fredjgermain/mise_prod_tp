import re 
import pandas as pd 
import holidays 
from portion import Interval 

# For schema validation 
import pandera.pandas as pa 
from pandera.typing import Series 

from sklearn.compose import ColumnTransformer 
from sklearn.preprocessing import OneHotEncoder 



# TIME FIELDS -----------------------------------------------------------------
TIME_FIELD = 'date' 
TIME_DELTA = '1D' 

RAW_TABLE = 'raw_holiday' 
CURATED_TABLE = 'curated_holiday' 
PIPELINE_NAME = 'holiday_pipeline' 


def clean_string(text:str):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', '_', text)
    text = text.strip('_')
    return text


# LIST ALL POSSIBLE HOLIDAYs BETWEEn 2020 to 2031 
# helps with one-hot encoding per holiday 
HOLIDAY_YEARS = range(2020, 2031)       # several years, so every "(observed)" variant appears 
ALL_HOLIDAYS = sorted({clean_string(n) for n in holidays.US(years=HOLIDAY_YEARS).values()} | {clean_string("New Year's Eve")}) 


# SCHEMA ----------------------------------------------------------------------
class HolidayRawSchema(pa.DataFrameModel): 
    # date (daily): should always be unique 
    date: Series[pa.DateTime] = pa.Field(unique=True) 

    # holiday name 
    holiday: Series[str] 

    # Dataframe wise validation -----------
    @pa.dataframe_check
    def dates_sorted(cls, df: pd.DataFrame) -> bool:
        return df[TIME_FIELD].is_monotonic_increasing


class HolidayCuratedSchema(pa.DataFrameModel): 
    # date (daily): should always be unique 
    date: Series[pa.DateTime] = pa.Field(unique=True) 

    # holiday name 
    holiday: Series[str] 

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


    # VALIDATE CORRECT one-hot encoding and correct labeling. 
    # @pa.dataframe_check
    # def one_hot_encoding_validation(cls, df: pd.DataFrame) -> bool: 
    #     return True/False 




# FETCHER ---------------------------------------------------------------------  
def holiday_fetcher(interval: Interval) -> pd.DataFrame:
    if interval.empty:
        return pd.DataFrame({'date': pd.Series(dtype='datetime64[ns]'), 'holiday': pd.Series(dtype=str)})

    years = list(range(pd.Timestamp(interval.lower).year, pd.Timestamp(interval.upper).year + 1))
    df = holiday_fetch_realized(years)

    in_interval = df['date'].apply(lambda d: d in interval)
    return df[in_interval].reset_index(drop=True)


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
def holiday_transformer(data: pd.DataFrame, interval: Interval) -> pd.DataFrame:
    dates = pd.date_range(
        start=pd.Timestamp(interval.lower),
        end=pd.Timestamp(interval.upper),
        freq='D',
    )

    trf = data.set_index(TIME_FIELD).sort_index()
    trf = trf.reindex(dates, fill_value='')      # matches holidays by date; other days get ''
    trf.index.name = TIME_FIELD

    return trf.reset_index()                     # date back as a column, index 0..n


# FEATURES ---------------------------------------------------------------------
def holiday_features(_df:pd.DataFrame) -> pd.DataFrame: 
    encode = ColumnTransformer(
        [
            ("date", "passthrough", ["date"]),
            ("holiday", OneHotEncoder(categories=[[""] + ALL_HOLIDAYS], drop=[""], handle_unknown="ignore", sparse_output=False, dtype=int), ["holiday"]),
            #('holiday', OneHotEncoder(categories=[[""] + ALL_HOLIDAYS], drop=[""], handle_unknown="ignore", sparse_output=False, dtype=int) ), 
            #("holiday", OneHotEncoder(drop=[""], handle_unknown="ignore", sparse_output=False, dtype=int), ["holiday"])
        ],
        remainder="passthrough",
        verbose_feature_names_out=False, 
    )
    encode.set_output(transform="pandas") 
    # one hot-encoding 
    #return _df.copy() 
    return encode.fit_transform(_df) 



# FORECASTING -------------------------------------------------------------------
def holiday_future(interval:Interval) -> pd.DataFrame:
    '''
    holiday_fetcher can return realized and future values both. 
    '''
    return holiday_fetcher(interval)

