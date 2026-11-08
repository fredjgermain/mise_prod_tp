import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday
from common.app.domainconfig import DomainConfig


WEATHER_CONFIG = DomainConfig( 
    pipeline_name=weather.PIPELINE_NAME, 
    time_field=weather.TIME_FIELD, 
    time_delta=weather.TIME_DELTA, 
    raw_table=weather.RAW_TABLE, 
    raw_schema=weather.WeatherRawSchema, 
    curated_table=weather.CURATED_TABLE, 
    curated_schema=weather.WeatherCuratedSchema, 
    fetcher=weather.weather_fetcher, 
    transformer=weather.weather_transformer, 
    ) 

TAXI_CONFIG = DomainConfig( 
    pipeline_name=taxi.PIPELINE_NAME, 
    time_field=taxi.TIME_FIELD, 
    time_delta=taxi.TIME_DELTA, 
    raw_table=taxi.RAW_TABLE, 
    raw_schema=taxi.TaxiRawSchema, 
    curated_table=taxi.CURATED_TABLE, 
    curated_schema=taxi.TaxiCuratedSchema, 
    fetcher=taxi.taxi_fetcher, 
    transformer=taxi.taxi_transformer, 
    )

HOLIDAY_CONFIG = DomainConfig(
    pipeline_name=holiday.PIPELINE_NAME, 
    time_field=holiday.TIME_FIELD, 
    time_delta=holiday.TIME_DELTA, 
    raw_table=holiday.RAW_TABLE, 
    raw_schema=holiday.HolidayRawSchema, 
    curated_table=holiday.CURATED_TABLE, 
    curated_schema=holiday.HolidayCuratedSchema, 
    fetcher=holiday.holiday_fetcher, 
    transformer=holiday.holiday_transformer, 
)