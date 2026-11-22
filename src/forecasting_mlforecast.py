# python src/forecasting_mlforecast.py
# python src/forecasting_mlforecast.py --horizon 168 --out ../artifacts/forecast.csv

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import portion as P
import tyro
from mlforecast import MLForecast

import common.domain.holiday as holiday
import common.domain.taxi as taxi
import common.domain.weather as weather
from common.infra.local_repository import LocalRepository
from common.utils import schema_validations
from init_db import DEFAULT_DB
from training_mlforecast import DAY, DS, ID, MODEL_OUTPUT, Y, exog_daily, hourly_exog, read_curated


HOUR = pd.Timedelta(hours=1)
DAY_DELTA = pd.Timedelta(days=1)
PRED = "Y_pred"

# (curated table, curated schema, transformer, featurer, future fetcher): daily exogenous sources
EXOG_SOURCES = [
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_transformer,
     weather.weather_features, weather.weather_future),
    (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday.holiday_transformer,
     holiday.holiday_features, holiday.holiday_future),
]


# DATA ------------------------------------------------------------------------
def load_model(path: Path) -> tuple[MLForecast, dict]:
    '''Model saved by training_mlforecast.py, and its meta.json.'''
    fcst = MLForecast.load(path)
    meta = json.loads((path / "meta.json").read_text())
    return fcst, meta


def read_history(repo: LocalRepository, series_id: str, exog_cols: list[str]) -> pd.DataFrame:
    '''
    Realized taxi series in mlforecast's format (unique_id, ds, y + exog columns).
    new_df must have the exog columns the model was trained with; their past values aren't used
    to predict (only X_df's are), so hours outside the stored exog are filled with 0.
    '''
    df = read_curated(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema)
    df = df.rename(columns={taxi.TIME_FIELD: DS, taxi.Y_NAME: Y})[[DS, Y]]
    df[Y] = df[Y].astype(float)
    df = df.merge(hourly_exog(df[DS], exog_daily(repo)), on=DS, how="left")
    df[exog_cols] = df[exog_cols].fillna(0)
    df.insert(0, ID, series_id)
    return df[[ID, DS, Y] + exog_cols]


def source_days(repo: LocalRepository, source: tuple, days: P.Interval) -> pd.DataFrame:
    '''
    One curated-like row per day of `days`: stored rows where the table has them,
    the source's future fetcher (+ transformer) for the days after its last stored day.
    '''
    table, schema, transformer, _, future = source
    stored = read_curated(repo, table, schema)
    stored_last = stored[DAY].max()

    known = days & P.closed(-P.inf, stored_last)
    unknown = days & P.closed(stored_last + DAY_DELTA, P.inf)

    parts = []
    if not known.empty:
        parts.append(stored[stored[DAY].apply(lambda d: d in known)])
    if not unknown.empty:
        fetched = future(unknown).sort_values(DAY).reset_index(drop=True)
        parts.append(transformer(fetched, unknown))
    df = pd.concat(parts, ignore_index=True)

    invalids = schema_validations(df, schema)                 # sorted, continuous, right dtypes
    if not invalids.empty:
        raise ValueError(f"{table} over {days}: validation failed ({len(invalids)} failure(s))")
    expected = pd.date_range(pd.Timestamp(days.lower), pd.Timestamp(days.upper), freq="D")
    missing = expected.difference(df[DAY])
    if len(missing):
        raise ValueError(f"{table}: no data for {[d.date() for d in missing]}")
    return df


def future_exog(repo: LocalRepository, hours: pd.Series, exog_cols: list[str], series_id: str) -> pd.DataFrame:
    '''X_df for mlforecast: unique_id, ds and the exog columns the model was trained with, for every hour.'''
    days = P.closed(hours.min().normalize(), hours.max().normalize())

    daily = pd.DataFrame()
    for source in EXOG_SOURCES:
        featurer = source[3]
        featured = featurer(source_days(repo, source, days))
        featured.columns = [str(c) for c in featured.columns]
        daily = featured if daily.empty else daily.merge(featured, on=DAY, how="inner")

    missing = [c for c in exog_cols if c not in daily.columns]
    if missing:
        raise ValueError(f"exog columns of the model not produced by the featurers: {missing}")

    X = hourly_exog(hours, daily)
    if X[exog_cols].isna().any().any():
        raise ValueError("NaN in future exog: a day is missing after the merge")
    return X[[DS] + exog_cols].assign(**{ID: series_id})[[ID, DS] + exog_cols]


# FORECAST --------------------------------------------------------------------
def forecast(repo: LocalRepository, model_path: Path, horizon: int) -> tuple[pd.DataFrame, dict]:
    '''
    Every hour from the last realized one to now + horizon.
    The hours before now are forecast too: their predictions feed the lags of the hours after now.
    '''
    fcst, meta = load_model(model_path)
    series_id = meta["series_id"]

    history = read_history(repo, series_id, meta["exog_cols"])
    last = pd.Timestamp(history[DS].max())
    now = pd.Timestamp.now().floor("h")
    end = now + horizon * HOUR
    if end <= last:
        raise ValueError(f"nothing to forecast: end {end} is not after the last realized hour {last}")

    hours = pd.Series(pd.date_range(last + HOUR, end, freq="h"))
    X_df = future_exog(repo, hours, meta["exog_cols"], series_id)

    # new_df: the history as it is today, possibly more recent than at training time
    pred = fcst.predict(h=len(hours), new_df=history, X_df=X_df)

    out = pd.DataFrame({
        "time": pred[DS],
        PRED: pred[meta["model"]].clip(lower=0).round().astype(int),
    })
    out["upcoming"] = out["time"] >= now                   # False: between the last realized hour and now
    info = {"last": last, "now": now, "end": end, "trained_last": pd.Timestamp(meta["last_ds"])}
    return out, info


# CLI -------------------------------------------------------------------------
@dataclass
class ForecastMlforecastCliDto:
    horizon: int = 24 * 15          # hours after now; weather forecasts reach 15 days ahead
    model: Path = MODEL_OUTPUT      # folder written by training_mlforecast.py
    db: Path = DEFAULT_DB
    out: Path | None = None         # optional CSV of the forecast


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(ForecastMlforecastCliDto, args=argv)

    t0 = pd.Timestamp.now()
    forecasted, info = forecast(LocalRepository(str(args.db)), args.model, args.horizon)
    duration = (pd.Timestamp.now() - t0).total_seconds()

    upcoming = forecasted["upcoming"]
    print(f"model trained up to {info['trained_last']} | last realized {info['last']} "
          f"| now {info['now']} | end {info['end']}")
    print(f"{len(forecasted)} hours forecast in {duration:.2f} s "
          f"({(~upcoming).sum()} before now, {upcoming.sum()} from now)")
    print(forecasted)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        forecasted.to_csv(args.out, index=False)
        print(f"saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())