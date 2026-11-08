import pandas as pd

import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday
from common.app.ports import IRepository
from common.utils import schema_validations


# (curated table, schema, features function), taxi first: it is the frame the others merge into
FEATURE_SOURCES = [
    (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi.taxi_features),
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_features),
    (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday.holiday_features),
]


def load_featured(repo: IRepository, sources=FEATURE_SOURCES) -> pd.DataFrame:
    '''Read, validate and featurize each curated table, then merge them on the normalized "date".'''
    featured = pd.DataFrame()
    for table, schema, features in sources:
        df = pd.DataFrame(repo.read(table))
        df = df.sort_values("date").reset_index(drop=True) # SQL cannot guarantee sorting 
        invalids = schema_validations(df, schema)
        if not invalids.empty:
            raise ValueError(f"{table}: pre-wrangling validation failed ({len(invalids)} failure(s))")
        featured = features(df) if featured.empty else pd.merge(featured, features(df), on="date", how="left")
    return featured
