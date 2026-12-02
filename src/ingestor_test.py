
import pandas as pd 
import domain.weather as weather
import domain.taxi as taxi
from common.ingestor import Ingestor, SourceConfig

import portion as P 
from portion import Interval 
from init_db import DEFAULT_DB


taxi_source:SourceConfig = SourceConfig(
    raw_table = taxi.RAW_TABLE, 
    curated_table = taxi.CURATED_TABLE, 
    time_field = taxi.TIME_FIELD, 
    time_delta = taxi.TIME_DELTA, 
    raw_schema = taxi.TaxiRawSchema, 
    curated_schema=taxi.TaxiCuratedSchema, 
    fetcher= taxi.taxi_features, 
    transformer=taxi.taxi_transformer, 
    future_fetcher= taxi.taxi_future, 
    )


weather_source:SourceConfig = SourceConfig(
    raw_table = weather.RAW_TABLE, 
    curated_table = weather.CURATED_TABLE, 
    time_field = weather.TIME_FIELD, 
    time_delta = weather.TIME_DELTA, 
    raw_schema = weather.WeatherRawSchema, 
    curated_schema=weather.WeatherCuratedSchema, 
    fetcher= weather.weather_features, 
    transformer=weather.weather_transformer, 
    future_fetcher= weather.weather_future, 
    )

today = pd.Timestamp.today().normalize()



# 1. stored only: no network
taxi_stored    = P.closed(pd.Timestamp("2026-09-01 00:00"), pd.Timestamp("2026-09-30 23:00"))   # 720 hours
weather_stored = P.closed(pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-30"))               # 30 days

# 2. straddles the end of the stored data: stored part + fetched part
weather_mixed  = P.closed(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-12-10"))   # 7 stored + 7 from the archive
taxi_mixed     = P.openclosed(pd.Timestamp("2026-09-30 23:00"), pd.Timestamp("2026-10-01 05:00"))   # 6 placeholders (taxi_future)


ing = Ingestor(DEFAULT_DB, weather_source) 
df = ing.ingest(weather_mixed) 

print(df) 

