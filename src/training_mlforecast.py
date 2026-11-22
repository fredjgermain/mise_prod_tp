# python src/training_mlforecast.py
# python src/training_mlforecast.py --test-hours 1584 --cv-windows 3

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from mlforecast import MLForecast
from mlforecast.lag_transforms import ExponentiallyWeightedMean, RollingMean, RollingStd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

import common.domain.holiday as holiday
import common.domain.taxi as taxi
import common.domain.weather as weather
from common.infra.local_repository import LocalRepository
from common.utils import schema_validations
from init_db import DEFAULT_DB


# CONSTANTS -------------------------------------------------------------------
ID, DS, Y = "unique_id", "ds", "y"          # mlforecast's long format
SERIES_ID = "taxi"                           # a single series
MODEL = "xgb"                                # name of the model in mlforecast's output columns
DAY = "date"                                 # time column of the curated tables, daily merge key

DEFAULT_PARAMS = {
    "max_depth": 8,
    "learning_rate": 0.03,
    "n_estimators": 700,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 7,
}

LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168]
LAG_TRANSFORMS = {
    1: [RollingMean(window_size=168), RollingStd(window_size=168),      # on y.shift(1), as lags_compute
        RollingMean(window_size=336), RollingStd(window_size=336),
        ExponentiallyWeightedMean(alpha=2 / 25)],                       # span 24
}
DATE_FEATURES = ["hour", "dayofweek", "month"]   # strings only: the saved model needs no custom function

# realistic horizon: ~2 months of publication delay + 15 days of forecast
DEFAULT_TEST_HOURS = 24 * 66

ARTIFACTS = Path(__file__).parent.parent / "artifacts"
MODEL_OUTPUT = ARTIFACTS / "mlforecast"                 # folder written by MLForecast.save
METRIC_OUTPUT = ARTIFACTS / "mlforecast_metrics.json"

# (curated table, curated schema, featurer): daily exogenous sources
EXOG_SOURCES = [
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_features),
    (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday.holiday_features),
]


# DATA ------------------------------------------------------------------------
def read_curated(repo: LocalRepository, table: str, schema) -> pd.DataFrame:
    '''Curated table, sorted and validated.'''
    df = pd.DataFrame(repo.read(table))
    if df.empty:
        raise ValueError(f"{table}: empty")
    df.columns = [str(c) for c in df.columns]   # SQLAlchemy returns quoted_name keys; sklearn wants plain str
    df[DAY] = pd.to_datetime(df[DAY])
    df = df.sort_values(DAY).reset_index(drop=True)          # SQL cannot guarantee sorting
    invalids = schema_validations(df, schema)
    if not invalids.empty:
        raise ValueError(f"{table}: validation failed ({len(invalids)} failure(s))")
    return df


def exog_daily(repo: LocalRepository) -> pd.DataFrame:
    '''Weather and holiday features, one row per day covered by every source.'''
    exog = pd.DataFrame()
    for table, schema, featurer in EXOG_SOURCES:
        featured = featurer(read_curated(repo, table, schema))
        exog = featured if exog.empty else exog.merge(featured, on=DAY, how="inner")
    return exog


def hourly_exog(hours: pd.Series, daily: pd.DataFrame) -> pd.DataFrame:
    '''One row per hour (ds): the daily exog columns of that hour's day.'''
    df = pd.DataFrame({DS: hours.to_numpy(), DAY: pd.DatetimeIndex(hours).normalize()})
    return df.merge(daily, on=DAY, how="left").drop(columns=DAY)


def load_series(repo: LocalRepository, start: datetime | None, end: datetime | None) -> tuple[pd.DataFrame, list[str]]:
    '''
    Long format for mlforecast: unique_id, ds, y + one column per exog feature.
    Restricted to the hours where taxi and every exog source have data, and to [start, end].
    '''
    target = read_curated(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema)
    daily = exog_daily(repo)
    exog_cols = [c for c in daily.columns if c != DAY]

    df = target.rename(columns={taxi.TIME_FIELD: DS, taxi.Y_NAME: Y})
    df = df.merge(hourly_exog(df[DS], daily), on=DS, how="left")
    df = df.dropna(subset=exog_cols)                          # hours outside the exog coverage
    if start is not None:
        df = df[df[DS] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df[DS] <= pd.Timestamp(end)]
    if df.empty:
        raise ValueError("no hour with both taxi and exog data in the requested interval")

    # lags are taken by position: the series must have no gap
    expected = pd.date_range(df[DS].min(), df[DS].max(), freq="h")
    missing = expected.difference(df[DS])
    if len(missing):
        raise ValueError(f"{len(missing)} missing hours between {df[DS].min()} and {df[DS].max()}, "
                         f"first: {missing[0]} (exog has a gap?)")

    df[Y] = df[Y].astype(float)
    df.insert(0, ID, SERIES_ID)
    return df[[ID, DS, Y] + exog_cols].reset_index(drop=True), exog_cols


# MODEL -----------------------------------------------------------------------
def make_forecaster(params: dict) -> MLForecast:
    return MLForecast(
        models={MODEL: XGBRegressor(**params)},
        freq="h",
        lags=LAGS,
        lag_transforms=LAG_TRANSFORMS,
        date_features=DATE_FEATURES,
    )


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    '''Same metrics as TrainerPipeline.eval (without Ljung-Box).'''
    residuals = y_true - y_pred
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mean_y = y_true.mean()
    return {
        "n": int(len(y_true)),
        "mae": float(mae),
        "rmse": rmse,
        "mae_pct": float(mae / mean_y),
        "rmse_pct": float(rmse / mean_y),
        "r2": float(r2_score(y_true, y_pred)),
        "residual_mean": float(residuals.mean()),
        "residual_std": float(residuals.std()),
    }


# EVALUATION ------------------------------------------------------------------
def evaluate_holdout(df: pd.DataFrame, exog_cols: list[str], split: pd.Timestamp,
                     test_hours: int, params: dict) -> dict:
    '''
    Trains on ds <= split, tests on the `test_hours` hours after it, two ways:
    - recursive: predictions feed the lags, as in production (the realistic score);
    - one_step: every lag comes from realized values (comparable to training_orchestration's score).
    '''
    train = df[df[DS] <= split]
    test = df[df[DS] > split].head(test_hours)
    if train.empty or test.empty:
        raise ValueError(f"split {split}: train={len(train)} rows, test={len(test)} rows")

    fcst = make_forecaster(params)
    fcst.fit(train, static_features=[], as_numpy=True)

    # recursive: the whole test period in one predict call
    pred = fcst.predict(h=len(test), X_df=test[[ID, DS] + exog_cols])
    recursive = test[[DS, Y]].merge(pred[[DS, MODEL]], on=DS)
    recursive[MODEL] = recursive[MODEL].clip(lower=0)

    # one step: features computed from realized values, same fitted model
    prep = fcst.preprocess(df[df[DS] <= test[DS].max()], static_features=[])
    rows = prep[prep[DS] > split]
    one_step = rows[[DS, Y]].copy()
    one_step[MODEL] = np.clip(fcst.models_[MODEL].predict(rows[fcst.ts.features_order_].to_numpy()), 0, None)

    return {
        "split": split.isoformat(),
        "test_start": test[DS].min().isoformat(),
        "test_end": test[DS].max().isoformat(),
        "n_train": int(len(train)),
        "recursive": metrics(recursive[Y], recursive[MODEL]),
        "one_step": metrics(one_step[Y], one_step[MODEL]),
    }


def evaluate_cv(df: pd.DataFrame, n_windows: int, test_hours: int, params: dict) -> dict:
    '''Recursive backtest over n consecutive windows of test_hours (one refit per window).'''
    cv = make_forecaster(params).cross_validation(
        df, n_windows=n_windows, h=test_hours, step_size=test_hours, static_features=[], as_numpy=True)
    cv[MODEL] = cv[MODEL].clip(lower=0)
    windows = [
        {"cutoff": cutoff.isoformat()} | metrics(w[Y], w[MODEL])
        for cutoff, w in cv.groupby("cutoff")
    ]
    return {
        "n_windows": n_windows,
        "windows": windows,
        "mean_r2": float(np.mean([w["r2"] for w in windows])),
        "mean_mae_pct": float(np.mean([w["mae_pct"] for w in windows])),
    }


# CLI -------------------------------------------------------------------------
@dataclass
class TrainMlforecastCliDto:
    start: datetime | None = None
    end: datetime | None = None
    split: datetime | None = None           # default: last hour - test_hours
    test_hours: int = DEFAULT_TEST_HOURS    # recursive test horizon
    cv_windows: int = 0                     # 0: no cross-validation (one fit per window, slower)
    param: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    model_out: Path = MODEL_OUTPUT
    metrics_out: Path = METRIC_OUTPUT
    db: Path = DEFAULT_DB


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(TrainMlforecastCliDto, args=argv)
    repo = LocalRepository(str(args.db))

    df, exog_cols = load_series(repo, args.start, args.end)
    last = pd.Timestamp(df[DS].max())
    split = pd.Timestamp(args.split) if args.split else last - pd.Timedelta(hours=args.test_hours)
    print(f"series {df[DS].min()} -> {last} | {len(df)} hours | {len(exog_cols)} exog columns")

    # evaluation
    report = {"holdout": evaluate_holdout(df, exog_cols, split, args.test_hours, args.param)}
    if args.cv_windows > 0:
        report["cv"] = evaluate_cv(df, args.cv_windows, args.test_hours, args.param)

    # final model: every hour, saved for a separate forecasting script
    fcst = make_forecaster(args.param)
    fcst.fit(df, static_features=[], as_numpy=True)
    args.model_out.mkdir(parents=True, exist_ok=True)
    fcst.save(args.model_out)

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "series_id": SERIES_ID,
        "model": MODEL,
        "first_ds": df[DS].min().isoformat(),
        "last_ds": last.isoformat(),                   # predict(h) starts at last_ds + 1h
        "exog_cols": exog_cols,                        # columns X_df must have, besides unique_id and ds
        "lags": LAGS,
        "date_features": DATE_FEATURES,
        "params": args.param,
    }
    (args.model_out / "meta.json").write_text(json.dumps(meta, indent=2))

    report |= {"model_out": str(args.model_out), "params": args.param}
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(report, indent=2))

    h = report["holdout"]
    print(f"holdout {h['test_start']} -> {h['test_end']} ({h['recursive']['n']} hours)")
    print(f"  recursive  r2 {h['recursive']['r2']:.3f} | mae {h['recursive']['mae']:.1f} ({h['recursive']['mae_pct']:.1%})")
    print(f"  one step   r2 {h['one_step']['r2']:.3f} | mae {h['one_step']['mae']:.1f} ({h['one_step']['mae_pct']:.1%})")
    if "cv" in report:
        print(f"  cv ({args.cv_windows} windows)  mean r2 {report['cv']['mean_r2']:.3f} | mean mae {report['cv']['mean_mae_pct']:.1%}")
    print(f"model saved to {args.model_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())