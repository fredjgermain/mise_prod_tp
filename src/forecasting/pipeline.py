import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import portion as P


from common.utils import schema_validations

from forecasting.config import ForecastConfig
from forecasting.context import ForecastContext


DATE = "date"       # time column of the curated tables, and the daily merge key once featurized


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
        df = pd.DataFrame(self.config.repo.read(table))
        if df.empty:
            return df
        df[DATE] = pd.to_datetime(df[DATE])
        df = df.sort_values(DATE).reset_index(drop=True)      # SQL cannot guarantee sorting
        self._validate(df, schema, f"{table} (stored)")
        return df


    def _predict(self, featured_rows: pd.DataFrame) -> np.ndarray:
        '''Merge the exogenous features, align to the training columns, predict (int >= 0).'''
        rows = featured_rows.merge(self.context.exog, on=DATE, how="left")
        X = rows.reindex(columns=self.context.features, fill_value=0)     # missing holiday columns -> 0
        return self.context.model.predict(X).clip(0).round().astype(int)


    # steps ------------------------------------------------------------------
    def load_model(self) -> None:
        saved = joblib.load(self.config.model_path)
        self.context.model = saved["model"]
        self.context.features = saved["features"]
        self.context.direct = saved.get("direct", False)      # older files: recursive model


    def ingest(self) -> None:
        '''Curated history + one placeholder row per hour from the last realized hour to `end`.'''
        table, schema, _, _, future = self.config.target_source

        history = self._read_curated(table, schema)
        if len(history) < self.config.history_hours:
            raise ValueError(f"{table}: {len(history)} rows, need at least {self.config.history_hours}")

        last = history[DATE].max()
        future_interval = P.openclosed(last, pd.Timestamp(self.config.end))
        placeholders = future(future_interval)
        if placeholders.empty:
            raise ValueError(f"nothing to forecast: end {self.config.end} is not after the last realized hour {last}")

        completed = pd.concat([history, placeholders], ignore_index=True)
        self._validate(completed, schema, f"{table} + placeholders")      # no gap, no overlap

        self.context.last = last
        self.context.forecast_interval = future_interval
        self.context.completed = completed


    def load_exog(self) -> None:
        '''Weather and holiday features for every day of the future interval.'''
        fi = self.context.forecast_interval
        days = P.closed(pd.Timestamp(fi.lower).normalize(), pd.Timestamp(fi.upper).normalize())

        exog = pd.DataFrame()
        for table, schema, transformer, featurer, future in self.config.exog_sources:
            df = future(days)
            df = df.sort_values(DATE).reset_index(drop=True)
            df = transformer(df, days)                        # one row per day
            self._validate(df, schema, f"{table} over {days}")
            featured = featurer(df)
            exog = featured if exog.empty else pd.merge(exog, featured, on=DATE, how="left")

        self.context.exog = exog


    def forecast(self) -> pd.DataFrame:
        self.context.start_time = datetime.now()
        predicted = self._forecast_direct() if self.context.direct else self._forecast_recursive()

        tf = self.config.time_field
        forecasted = predicted[predicted[tf] >= pd.Timestamp(self.config.start)].reset_index(drop=True)

        self.context.forecasted = forecasted
        self.context.end_time = datetime.now()
        return forecasted


    def run(self) -> ForecastContext:
        try:
            self.load_model()
            self.ingest()
            self.load_exog()
            self.forecast()
        except Exception as e:
            self.context.error = e
            raise
        return self.context


    # forecasting strategies -------------------------------------------------
    def _forecast_recursive(self) -> pd.DataFrame:
        '''One hour at a time: each prediction becomes Y for the next hours' lags.'''
        _, _, _, featurer, _ = self.config.target_source
        tf, target, n = self.config.time_field, self.config.target, self.config.history_hours

        series = self.context.completed.copy()                # index 0..len-1 (concat ignore_index)
        rows = []
        for i in series.index[series[DATE] > self.context.last]:
            t = series.loc[i, DATE]
            window = series.iloc[i - n : i + 1]                # i >= n: checked in ingest
            row = featurer(window).tail(1)
            if row.empty or row[tf].iloc[0] != t:
                raise ValueError(f"no complete features for {t}: history_hours too short for the featurer?")

            y = int(self._predict(row)[0])
            series.loc[i, target] = y
            rows.append((t, y))

        return pd.DataFrame(rows, columns=[tf, self.config.pred])


    def _forecast_direct(self) -> pd.DataFrame:
        '''Whole horizon at once: the features only read realized hours (a year back).'''
        _, _, _, featurer, _ = self.config.target_source
        tf = self.config.time_field

        featured = featurer(self.context.completed)
        future = featured[featured[tf] > self.context.last].reset_index(drop=True)
        expected = int((self.context.completed[DATE] > self.context.last).sum())
        if len(future) != expected:
            raise ValueError(f"{expected - len(future)} future hours lost their features: history too short?")

        return pd.DataFrame({tf: future[tf], self.config.pred: self._predict(future)})
