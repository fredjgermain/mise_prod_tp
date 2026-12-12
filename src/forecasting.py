# python src/forecasting.py --horizon 360
# python src/forecasting.py --model models:/taxi_demand@challenger
# python src/forecasting.py --model artifacts/model.joblib --no-log

import sys
import time
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
import portion as P
import mlflow
import mlflow.xgboost

import tyro

from common.ports import IRepository
from common.ingestor import Ingestor
from infra.factory import make_repository 
from common.tracking import FORECAST_EXPERIMENT, MODEL_NAME, alias_version, setup_mlflow
from domain.sources import TAXI_SOURCE, WEATHER_SOURCE, HOLIDAY_SOURCE
from domain.feature_engineering import exog_features, lags_from_end, LAG_COLS, TARGET, TIME_FIELD
from common.model_func import forecast, load_model

from init_db import DEFAULT_DB


DEFAULT_MODEL = f"models:/{MODEL_NAME}@champion"


def load(model: str):
    '''(model, features, version): from the registry (models:/..., runs:/...) or a joblib file.'''
    if model.startswith(("models:/", "runs:/")):
        features = mlflow.models.get_model_info(model).signature.inputs.input_names()
        alias = model.split("@")[1] if "@" in model else None
        return mlflow.xgboost.load_model(model), features, alias_version(alias) if alias else None
    m, features = load_model(model)
    return m, list(features), None


@dataclass
class ForecastCliDto:
    horizon: int = 24 * 15          # hours after now; weather forecasts reach 15 days ahead
    db: Path = DEFAULT_DB
    model: str = DEFAULT_MODEL      # registry URI, or a joblib path
    fetch_future: bool = True       # False: stored weather/holidays only (no network)
    log: bool = True                # log the forecast as an MLflow run


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(ForecastCliDto, args=argv)
    setup_mlflow(FORECAST_EXPERIMENT)
    t0 = time.perf_counter()

    repo:IRepository = make_repository(args.db) 
    dft, taxi_interval = Ingestor(repo, TAXI_SOURCE).ingest_curated()
    now = pd.Timestamp.now().floor("h")
    start = taxi_interval.upper + pd.Timedelta(hours=1)        # 1 hour after the end of taxi curated
    end = now + pd.Timedelta(hours=args.horizon)               # now + forecasting horizon
    future_interval = P.closed(start, end)

    dfw = Ingestor(repo, WEATHER_SOURCE).ingest(future_interval, block_future=not args.fetch_future)
    dfh = Ingestor(repo, HOLIDAY_SOURCE).ingest(future_interval, block_future=not args.fetch_future)
    X_future = exog_features(future_interval, dfw, dfh)
    expected = pd.date_range(start, end, freq="h")             # issue 8: every hour must have its exogenous features
    if not X_future[TIME_FIELD].reset_index(drop=True).equals(pd.Series(expected, name=TIME_FIELD)):
        missing = expected.difference(X_future[TIME_FIELD])
        raise ValueError(f"exogenous features missing for {len(missing)} hour(s) from {missing.min()} "
                         f"(weather/holidays not stored that far? try without --no-fetch-future)")

    model, features, version = load(args.model)
    exog_cols = features[len(LAG_COLS):]                       # training order: lags first, then exog
    if features[:len(LAG_COLS)] != list(LAG_COLS) or set(exog_cols) - set(X_future.columns):
        raise ValueError(f"{args.model}: features don't match lags + exog_features")

    y_pred = forecast(model, lags_from_end, dft[TARGET].to_numpy(dtype=float), X_future[exog_cols].to_numpy(dtype=float))
    forecasted = pd.DataFrame({TIME_FIELD: X_future[TIME_FIELD], "Y_pred": np.clip(np.round(y_pred), 0, None).astype(int)})
    forecasted["upcoming"] = forecasted[TIME_FIELD] >= now
    duration = time.perf_counter() - t0
    upcoming = forecasted[forecasted["upcoming"]]

    if args.log:
        with mlflow.start_run(run_name=f"forecast_{now:%Y%m%d_%H}") as run:
            mlflow.set_tags({"stage": "forecasting", "model": args.model, "model_version": str(version)})
            mlflow.log_params({"horizon": args.horizon, "last_realized": taxi_interval.upper.isoformat(),
                               "now": now.isoformat(), "end": forecasted[TIME_FIELD].max().isoformat()})
            mlflow.log_metrics({"n_hours": len(forecasted), "n_upcoming": len(upcoming), "duration_s": duration,
                                "upcoming_mean": float(upcoming["Y_pred"].mean()) if len(upcoming) else 0.0})
            mlflow.log_text(forecasted.to_csv(index=False), "forecast.csv")
        print(f"mlflow run {run.info.run_id}")

    print(f"model {args.model} (v{version}) | last realized {taxi_interval.upper} | now {now}")
    print(f"{len(forecasted)} hours forecast in {duration:.2f} s ({len(upcoming)} from now)")
    print(forecasted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
