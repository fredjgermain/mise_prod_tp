# python src/forecasting_orchestration.py --start "2026-09-01" --end "2026-11-20 23:00"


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

        return feat(history), placeholder


    def ingest_exog(self, interval:Interval) -> pd.DataFrame: 
        #

        exogs = pd.DataFrame()
        for table, schema, trf, feat, future in self.config.exog_sources: 
            history = self._read_curated(table, schema) 
            last = history[DATE].max() 

            # ! Interval could begin at target source last + 1 ? 
            historic_interval, future_interval = cut_interval(interval, last, "1D") 
    
            historic = history[history[DATE].apply(lambda t: t in historic_interval)].copy() 
            forecast = future(future_interval) 
            forecast = trf(forecast, future_interval) 

            df = feat(pd.concat([historic, forecast])) 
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



def calendar_features(_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Features that only depend on the timestamp. Input: curated taxi (hourly "date", Y).
    Output: "time" (hourly), "date" (normalized day, merge key), calendar columns and dummies.
    Not idempotent ("date" is normalized), so it refuses its own output.
    '''
    if 'time' in _df.columns:
        raise ValueError("calendar_features: input already has a 'time' column; pass curated data (date, Y)")

    df = _df.copy()
    df['time'] = df['date']
    df['hour'] = df['date'].dt.hour
    df['month'] = df['date'].dt.month
    df['date'] = df['date'].dt.normalize()
    df['dayofweek'] = df['date'].dt.day_of_week

    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['is_rush_morning'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
    df['is_rush_evening'] = ((df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Fixed category sets: the dummy columns don't depend on which values the frame contains
    # (a one-week forecast still gets every month_*, hour_* and dayofweek_* column).
    df['month'] = pd.Categorical(df['month'], categories=range(1, 13))
    df['hour'] = pd.Categorical(df['hour'], categories=range(24))
    df['dayofweek'] = pd.Categorical(df['dayofweek'], categories=range(7))

    df = pd.get_dummies(df, columns=['month'], drop_first=True, dtype=int)
    df = pd.get_dummies(df, columns=['hour'], drop_first=True, dtype=int)
    df = pd.get_dummies(df, columns=['dayofweek'], drop_first=True, dtype=int)
    return df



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



def is_continuous(df: pd.DataFrame, time_field: str = "date", freq: str = "h") -> bool:
    '''True if df[time_field] is sorted, unique, and has no gaps at the given freq.'''
    times = pd.DatetimeIndex(df[time_field])
    if times.empty:
        return True
    expected = pd.date_range(times.min(), times.max(), freq=freq)
    return times.is_unique and times.equals(expected)


def missing_times(df: pd.DataFrame, time_field: str = "date", freq: str = "h") -> pd.DatetimeIndex:
    times = pd.DatetimeIndex(df[time_field])
    return pd.date_range(times.min(), times.max(), freq=freq).difference(times)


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

    pipeline.load_model() 
    #pipeline._compute_interval(last, config.history_hours, config.horizon) 
    target, placeholder = pipeline.ingest_target() 

    interval = P.closed(pipeline.context.historic_interval.lower, pipeline.context.forecast_interval.upper) 
    exogs = pipeline.ingest_exog(interval) 

    X = pd.merge(target, exogs, on=DATE, how='inner') 

    print(calendar_features(placeholder)) 


    # predict the last line 300 times takes about ~3.5 sec   
    # X = X.tail(1) 
    # Y = X['Y'] 
    # X = X.drop(columns=[DATE, 'time', 'Y']) 

    # a = pd.Timestamp.now()
    # print(f'start forecast')
    # for _ in range(300):
    #     pred = pipeline.context.model.predict(X) 
    # b = pd.Timestamp.now() 
    # print(f'end forecast {b - a}') 

    # ingest data 

    return 0 


# def main(argv: list[str] | None = None) -> int:
#     args = tyro.cli(ForecastCliDto, args=argv)
#     config = ForecastConfig(
#         start=args.start, end=args.end,
#         model_path=MODEL_PATH, repo=LocalRepository(str(args.db)),
#         time_field="time", target="Y", pred="Y_pred",
#         target_source=TARGET_SOURCE, exog_sources=EXOG_SOURCES,
#     )
#     context = ForecastPipeline(config).run()
#     print(context.forecasted)
#     return 0


if __name__ == "__main__":
    sys.exit(main())
