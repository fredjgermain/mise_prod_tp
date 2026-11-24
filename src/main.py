


import uuid
import sys
import pandas as pd 
import joblib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import portion as P
from portion import Interval
from xgboost import XGBRegressor

import tyro

from common.utils import schema_validations
import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday
from common.infra.local_repository import LocalRepository 
from forecasting.config import ForecastConfig, Source 
from forecasting.context import ForecastContext 
#from forecasting.pipeline import ForecastContext, ForecastConfig 
from init_db import DEFAULT_DB 



MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.joblib"

TARGET_SOURCE = (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi.taxi_transformer, taxi.taxi_features, taxi.taxi_future)
EXOG_SOURCES = [
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_transformer, weather.weather_features, weather.weather_future),
    (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday.holiday_transformer, holiday.holiday_features, holiday.holiday_future),
]

DATE = "date"       # time column of the curated tables, and the daily merge key once featurized



def cut_interval(interval: Interval, cut: pd.Timestamp, step: str = "1h") -> tuple[Interval, Interval]:
    '''
    Split `interval` at `cut`: (part up to cut, included) and (part from cut + step).
    E.g. [a, b] cut at p -> [a, p], [p + 1h, b].
    '''
    #cut = pd.Timestamp(cut)
    left = interval & P.closed(-P.inf, cut)
    right = interval & P.closed(cut + pd.Timedelta(step), P.inf)
    return left, right



class ForecastPipeline:
    def __init__(self, config: ForecastConfig):
        self.config = config
        self.context = ForecastContext(run_id=str(uuid.uuid4()))

    @staticmethod
    def _validate(df: pd.DataFrame, schema, what: str) -> None:
        invalids = schema_validations(df, schema)
        if not invalids.empty:
            raise ValueError(f"{what}: validation failed ({len(invalids)} failure(s))")

    # helpers ----------------------------------------------------------------
    def _read_curated(self, table: str, schema) -> pd.DataFrame:
        df = pd.DataFrame(self.config.repo.read(table))
        if df.empty:
            return df
        df[DATE] = pd.to_datetime(df[DATE])
        df = df.sort_values(DATE).reset_index(drop=True)      # SQL cannot guarantee sorting
        self._validate(df, schema, f"{table} (stored)")
        return df


    # steps ------------------------------------------------------------------
    def load_model(self) -> None:
        saved = joblib.load(self.config.model_path)
        self.context.model = saved["model"]
        self.context.features = saved["features"]
        self.context.direct = saved.get("direct", False)      # older files: recursive model


    def _compute_interval(self, last:pd.Timestamp, historic:int, horizon:int) -> tuple[Interval, Interval]: 
        ''' 
        compute historic interval and forecast interval 
            historic interval = [last - historic -> last] 
            forecast interval = [last + 1 hour -> now + horizon] 
        update context 
        '''
        now = pd.Timestamp.now().floor("h") 
        a = last - pd.Timedelta(hours=historic)*2 
        b = now + pd.Timedelta(hours=horizon) 
        left, right = cut_interval( P.closed(a, b), last ) 
        
        self.context.historic_interval = left 
        self.context.forecast_interval = right 



    def ingest_target(self) -> None: 
        table, schema, _, feat, future = self.config.target_source 
        history = self._read_curated(table, schema) 
        last = history[DATE].max()

        # if len(history) < self.config.history_hours: 
        #     raise ValueError(f"{table}: {len(history)} rows, need at least {self.config.history_hours}") 

        self._compute_interval(last, self.config.history_hours, self.config.horizon) 
        
        history = history[history[DATE].apply(lambda t: t in self.context.historic_interval)] 
        placeholder = future(self.context.forecast_interval) 

        print(feat(history)) 
        print(placeholder) 



    def ingest_exog(self, interval:Interval) -> None: 
        #

        exogs = pd.DataFrame()
        for table, schema, trf, feat, future in self.config.exog_sources: 
            history = self._read_curated(table, schema) 
            last = history[DATE].max() 
            historic_interval, future_interval = cut_interval(interval, last, "1D") 
    
            historic = history[history[DATE].apply(lambda t: t in historic_interval)].copy() 
            forecast = future(future_interval) 
            forecast = trf(forecast, future_interval) 

            df = feat(pd.concat([historic, forecast])) 
            print(df.shape)
            exogs = df if exogs.empty else pd.merge(exogs, df, on=DATE, how='left') 

        return exogs



Y_NAME = 'Y'

SHORT_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168]
ROLLING_DAYS = [7, 14]
EWM_SPAN = 24

# every column lags_compute writes, in a fixed order (lags_at returns its values in this order)
LAG_COLS = (
    [f'lag_{lag}' for lag in SHORT_LAGS]
    + [f'rolling_{d}d_{stat}' for d in ROLLING_DAYS for stat in ('mean', 'std')]
    + ['lag_168_diff', 'ewm_24h']
)

# hours of history needed before an hour for its lag features to be complete:
# rolling_14d on Y.shift(1) reads the 336 hours before it
HISTORY_HOURS = max(ROLLING_DAYS) * 24


import numpy as np 

_EWM_ALPHA = 2 / (EWM_SPAN + 1)
_EWM_WEIGHTS = (1 - _EWM_ALPHA) ** np.arange(HISTORY_HOURS)[::-1]


def lags_at(y: np.ndarray, i: int) -> np.ndarray:
    '''
    LAG_COLS values for position i, read from y[:i] only. Same values as lags_compute gives for row i.
    Needs i >= HISTORY_HOURS.
    '''
    if i < HISTORY_HOURS:
        raise ValueError(f"lags_at: position {i} has fewer than {HISTORY_HOURS} hours before it")

    values = [y[i - lag] for lag in SHORT_LAGS]
    for d in ROLLING_DAYS:
        window = y[i - d * 24 : i]
        values += [window.mean(), window.std(ddof=1)]    # ddof=1, as pandas rolling std
    values.append(y[i - 168] - y[i - 1])                 # lag_168_diff
    past = y[i - HISTORY_HOURS : i]
    values.append((_EWM_WEIGHTS * past).sum() / _EWM_WEIGHTS.sum())     # ewm_24h
    return np.array(values, dtype=float)



@dataclass
class ForecastCliDto: 
    horizon: int = 24*15 # number of hours max 24*15 
    # db: Path = DEFAULT_DB 



def main(argv: list[str] | None = None) -> int: 
    args = tyro.cli(ForecastCliDto, args=argv) 

    config = ForecastConfig( 
        horizon=args.horizon, 
        model_path=MODEL_PATH, repo=LocalRepository(str(DEFAULT_DB)), 
        time_field="time", target="Y", pred="Y_pred", 
        target_source=TARGET_SOURCE, exog_sources=EXOG_SOURCES, 
    ) 
    pipeline = ForecastPipeline(config) 

    pipeline.ingest_target() 


    return 0 



if __name__ == "__main__":
    sys.exit(main())
