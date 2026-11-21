import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import portion as P
from portion import Interval

from common.utils import schema_validations

from forecasting.config import ExogSource, ForecastConfig
from forecasting.context import ForecastContext


HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def cut_interval(interval: Interval, cut: pd.Timestamp, step: pd.Timedelta) -> tuple[Interval, Interval]:
    '''Split `interval` at `cut`: (part up to cut, included), (part from cut + step).'''
    left = interval & P.closed(-P.inf, cut)
    right = interval & P.closed(cut + step, P.inf)
    return left, right


class ForecastPipeline:
    def __init__(self, config: ForecastConfig):
        self.config = config
        self.context = ForecastContext(run_id=str(uuid.uuid4()))


    # helpers ----------------------------------------------------------------
    @staticmethod
    def _validate(df: pd.DataFrame, schema, what: str) -> None:
        invalids = schema_validations(df, schema)
        if not invalids.empty:
            raise ValueError(f"{what}: validation failed ({len(invalids)} failure(s))")


    def _read_curated(self, table: str, schema) -> pd.DataFrame:
        date = self.config.date_field
        df = pd.DataFrame(self.config.repo.read(table))
        if df.empty:
            return df
        df[date] = pd.to_datetime(df[date])
        df = df.sort_values(date).reset_index(drop=True)      # SQL cannot guarantee sorting
        self._validate(df, schema, f"{table} (stored)")
        return df


    def _within(self, df: pd.DataFrame, interval: Interval) -> pd.DataFrame:
        '''Rows of df whose date is in interval.'''
        date = self.config.date_field
        return df[df[date].apply(lambda t: t in interval)].reset_index(drop=True)


    def _exog_days(self, source: ExogSource, days: Interval) -> pd.DataFrame:
        '''
        One curated-like row per day of `days`: stored rows where the table has them,
        source.future (+ transformer) for the days after the table's last one.
        '''
        date = self.config.date_field
        stored = self._read_curated(source.table, source.schema)
        stored_last = stored[date].max() if not stored.empty else pd.Timestamp(days.lower) - DAY
        known, unknown = cut_interval(days, stored_last, DAY)

        parts = []
        if not known.empty:
            parts.append(self._within(stored, known))
        if not unknown.empty:
            fetched = source.future(unknown).sort_values(date).reset_index(drop=True)
            parts.append(source.transformer(fetched, unknown))
        df = pd.concat(parts, ignore_index=True)
        self._validate(df, source.schema, f"{source.table} over {days}")     # sorted, no gap, no overlap

        expected = pd.date_range(pd.Timestamp(days.lower), pd.Timestamp(days.upper), freq="D")
        missing = expected.difference(df[date])
        if len(missing):
            raise ValueError(f"{source.table}: no data for {[d.date() for d in missing]}")
        return df


    # steps ------------------------------------------------------------------
    def load_model(self) -> None:
        saved = joblib.load(self.config.model_path)
        if saved.get("direct", False):
            raise ValueError(f"{self.config.model_path}: direct model, this pipeline is recursive")

        missing = [c for c in self.config.target.lag_cols if c not in saved["features"]]
        if missing:
            raise ValueError(f"{self.config.model_path}: the model was not trained with {missing}")

        self.context.model = saved["model"]
        self.context.booster = saved["model"].get_booster()
        self.context.features = list(saved["features"])


    def ingest_target(self) -> None:
        '''
        Intervals from now and the horizon, the y array (history then empty slots)
        and the placeholder rows of the hours to predict.
        '''
        target, cfg, ctx = self.config.target, self.config, self.context
        n = target.history_hours

        stored = self._read_curated(target.table, target.schema)
        if stored.empty:
            raise ValueError(f"{target.table}: empty")

        now = pd.Timestamp.now().floor("h")
        last = stored[cfg.date_field].max()
        end = now + cfg.horizon * HOUR
        if end <= last:
            raise ValueError(f"nothing to forecast: end {end} is not after the last realized hour {last}")

        history_interval = P.closed(last - (n - 1) * HOUR, last)
        forecast_interval = P.openclosed(last, end)

        history = self._within(stored, history_interval)
        if len(history) < n:
            raise ValueError(f"{target.table}: {len(history)} hours before {last}, need {n}")

        placeholders = target.future(forecast_interval)
        self._validate(pd.concat([history, placeholders], ignore_index=True),
                       target.schema, f"{target.table} + placeholders")     # no gap, no overlap

        y = np.zeros(n + len(placeholders), dtype=float)
        y[:n] = history[cfg.target_field].to_numpy(dtype=float)

        ctx.now, ctx.last, ctx.end = now, last, end
        ctx.history_interval, ctx.forecast_interval = history_interval, forecast_interval
        ctx.placeholders = placeholders
        ctx.y, ctx.first, ctx.k = y, n, 0


    def ingest_exog(self) -> None:
        '''Exogenous features, one row per day of the forecast interval.'''
        date, fi = self.config.date_field, self.context.forecast_interval
        days = P.closed(pd.Timestamp(fi.lower + HOUR).normalize(), pd.Timestamp(fi.upper).normalize())

        exog = pd.DataFrame()
        for source in self.config.exog_sources:
            featured = source.featurer(self._exog_days(source, days))
            exog = featured if exog.empty else pd.merge(exog, featured, on=date, how="inner")

        expected = len(pd.date_range(days.lower, days.upper, freq="D"))
        if len(exog) != expected:
            raise ValueError(f"exog: {len(exog)} days after merge, expected {expected}")
        self.context.exog = exog


    def build_matrix(self) -> None:
        '''
        Model input of every future hour, in the model's column order.
        Calendar and exogenous columns are final; the lag columns are filled by predict_next.
        '''
        cfg, ctx = self.config, self.context

        calendar = cfg.target.calendar(ctx.placeholders)
        rows = calendar.merge(ctx.exog, on=cfg.date_field, how="left")
        if len(rows) != len(calendar):
            raise ValueError("exog has duplicate dates")

        known = set(rows.columns) | set(cfg.target.lag_cols)
        missing = [c for c in ctx.features if c not in known]
        if missing:
            raise ValueError(f"features missing from calendar + exog: {missing}")

        X = rows.reindex(columns=ctx.features).to_numpy(dtype=float)     # lag columns: NaN until filled
        lag_idx = [ctx.features.index(c) for c in cfg.target.lag_cols]
        other = np.setdiff1d(np.arange(X.shape[1]), lag_idx)
        if np.isnan(X[:, other]).any():
            raise ValueError("NaN in calendar or exog features")

        ctx.X, ctx.lag_idx = X, lag_idx
        ctx.times = rows[cfg.time_field].reset_index(drop=True)


    @property
    def done(self) -> bool:
        return self.context.X is not None and self.context.k >= len(self.context.X)


    def predict_next(self) -> tuple[pd.Timestamp, int]:
        '''Predict the next hour: fill its lags from y, predict, write the prediction back into y.'''
        ctx = self.context
        if self.done:
            raise StopIteration("every hour of the forecast interval is predicted")

        k, i = ctx.k, ctx.first + ctx.k
        row = ctx.X[k:k + 1]                                        # view: writes go into X
        row[0, ctx.lag_idx] = self.config.target.lags_at(ctx.y, i)
        ctx.y[i] = max(0.0, round(float(ctx.booster.inplace_predict(row)[0])))
        ctx.k += 1
        return ctx.times[k], int(ctx.y[i])


    def forecast(self) -> pd.DataFrame:
        '''Predict every remaining hour, one at a time.'''
        cfg, ctx = self.config, self.context
        ctx.start_time = datetime.now()
        while not self.done:
            self.predict_next()

        ctx.forecasted = pd.DataFrame({
            cfg.time_field: ctx.times,
            cfg.pred_field: ctx.y[ctx.first:].astype(int),
        })
        ctx.end_time = datetime.now()
        return ctx.forecasted


    def upcoming(self) -> pd.DataFrame:
        '''Forecasted hours from now on (the ones between the last realized hour and now excluded).'''
        f, tf = self.context.forecasted, self.config.time_field
        return f[f[tf] >= self.context.now].reset_index(drop=True)


    def run(self) -> ForecastContext:
        try:
            self.load_model()
            self.ingest_target()
            self.ingest_exog()
            self.build_matrix()
            self.forecast()
        except Exception as e:
            self.context.error = e
            raise
        return self.context
