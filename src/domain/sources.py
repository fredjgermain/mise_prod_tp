import domain.weather as weather 
import domain.taxi as taxi 
import domain.holiday as holiday 
from common.source import SourceConfig 


TAXI_SOURCE:SourceConfig = SourceConfig(
    raw_table = taxi.RAW_TABLE, 
    curated_table = taxi.CURATED_TABLE, 
    time_field = taxi.TIME_FIELD, 
    time_delta = taxi.TIME_DELTA, 
    raw_schema = taxi.TaxiRawSchema, 
    curated_schema=taxi.TaxiCuratedSchema, 
    fetcher= taxi.taxi_fetcher, 
    transformer=taxi.taxi_transformer, 
    future_fetcher= taxi.taxi_future, 
    )

WEATHER_SOURCE:SourceConfig = SourceConfig(
    raw_table = weather.RAW_TABLE, 
    curated_table = weather.CURATED_TABLE, 
    time_field = weather.TIME_FIELD, 
    time_delta = weather.TIME_DELTA, 
    raw_schema = weather.WeatherRawSchema, 
    curated_schema=weather.WeatherCuratedSchema, 
    fetcher= weather.weather_fetcher, 
    transformer=weather.weather_transformer, 
    future_fetcher= weather.weather_future, 
    )

HOLIDAY_SOURCE:SourceConfig = SourceConfig(
    raw_table = holiday.RAW_TABLE, 
    curated_table = holiday.CURATED_TABLE, 
    time_field = holiday.TIME_FIELD, 
    time_delta = holiday.TIME_DELTA, 
    raw_schema = holiday.HolidayRawSchema, 
    curated_schema=holiday.HolidayCuratedSchema, 
    fetcher= holiday.holiday_fetcher, 
    transformer=holiday.holiday_transformer, 
    future_fetcher= holiday.holiday_future, 
    ) 
