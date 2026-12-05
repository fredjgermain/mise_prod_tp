# python src/forecasting.py --horizon 360

import sys
import pandas as pd 
from dataclasses import dataclass
from pathlib import Path
import portion as P 

import tyro

from common.ingestor import Ingestor 
from domain.sources import TAXI_SOURCE, WEATHER_SOURCE, HOLIDAY_SOURCE 
from domain.feature_engineering import exog_features, lags_from_end, TARGET, TIME_FIELD 
from common.model_func import forecast, load_model

from init_db import DEFAULT_DB


MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.joblib"


@dataclass
class ForecastCliDto:
    horizon: int = 24 * 15          # hours after now; weather forecasts reach 15 days ahead
    db: Path = DEFAULT_DB 
    model: Path = MODEL_PATH 


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(ForecastCliDto, args=argv)
    dft, taxi_interval = Ingestor(DEFAULT_DB, TAXI_SOURCE).ingest_curated() 
    start = taxi_interval.upper + pd.Timedelta(hours=1) # 1 hours after the end of taxi curated 
    end = pd.Timestamp.today() + pd.Timedelta(hours=args.horizon) # today + forecasting horizon 
    future_interval = P.closed(start, end) 

    dfw = Ingestor(DEFAULT_DB, WEATHER_SOURCE).ingest(future_interval, block_future=True) 
    dfh = Ingestor(DEFAULT_DB, HOLIDAY_SOURCE).ingest(future_interval, block_future=True) 
    
    X_future = exog_features(future_interval, dfw, dfh) 
    X_future = X_future.drop(columns=[TIME_FIELD]) 
    lags = lags_from_end(dft[TARGET].values) 

    print(lags.shape + X_future.shape) 

    # load model 
    model, _ = load_model(MODEL_PATH) 
    forecasted = forecast(model, lags_from_end, dft[TARGET].values, X_future.values) 

    print(forecasted) 
    return 0 


if __name__ == "__main__":
    sys.exit(main())
