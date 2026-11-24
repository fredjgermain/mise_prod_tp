'''
forecasting/: ForecastPipeline on synthetic data (temporary database, small model saved with joblib).

The taxi history ends 6 hours before now, so the forecast covers (last, now + horizon]:
the hours between the last realized one and now, then the horizon.
'''
import joblib
import numpy as np
import pandas as pd
import portion as P
import pytest
from xgboost import XGBRegressor

import common.domain.holiday as holiday
import common.domain.taxi as taxi
import common.domain.weather as weather
from forecasting.config import ExogSource, ForecastConfig, TargetSource
from forecasting.pipeline import ForecastPipeline, cut_interval
from conftest import make_holiday, make_taxi, make_weather, store

H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)
HORIZON = 30                    # hours after now: spans at least 2 days
GAP = 6                         # hours between the last realized hour and now
HISTORY = 24 * 20               # hours of stored taxi history

TARGET = TargetSource(
    table=taxi.CURATED_TABLE, schema=taxi.TaxiCuratedSchema, future=taxi.taxi_future,
    calendar=taxi.calendar_features, lags_at=taxi.lags_at, lag_cols=taxi.LAG_COLS,
    history_hours=taxi.HISTORY_HOURS,
)


class FakeWeatherFuture:
    '''Stands in for weather_future (no network): synthetic weather for the requested days.'''
    def __init__(self, skip_day=None):
        self.calls = []
        self.skip_day = skip_day

    def __call__(self, interval):
        self.calls.append(interval)
        df = make_weather(interval.lower, interval.upper, seed=2)
        if self.skip_day is not None:
            df = df[df["date"] != self.skip_day]
        return df.reset_index(drop=True)


def exog_sources(weather_future):
    return [
        ExogSource(weather.CURATED_TABLE, weather.WeatherCuratedSchema,
                   weather.weather_transformer, weather.weather_features, weather_future),
        ExogSource(holiday.CURATED_TABLE, holiday.HolidayCuratedSchema,
                   holiday.holiday_transformer, holiday.holiday_features, holiday.holiday_future),
    ]


def train_model(taxi_df, weather_df, holiday_df, extra_feature=False):
    '''Small model on the same features as training_orchestration (taxi + weather + holiday).'''
    data = (taxi.taxi_features(taxi_df)
            .merge(weather.weather_features(weather_df), on="date")
            .merge(holiday.holiday_features(holiday_df), on="date"))
    if extra_feature:
        data["not_in_exog"] = 1.0
    features = [c for c in data.columns if c not in ("Y", "time", "date")]
    model = XGBRegressor(n_estimators=30, max_depth=3, learning_rate=0.3).fit(data[features], data["Y"])
    return model, features


@pytest.fixture
def setup(repo, tmp_path):
    '''
    Stored: taxi up to `last`, weather and holidays up to the first forecast day.
    Returns make(**overrides) -> ForecastPipeline, plus the data used.
    '''
    now = pd.Timestamp.now().floor("h")
    last = now - GAP * H
    first_day = (last + H).normalize()                       # first day of the forecast

    taxi_df = make_taxi(last - (HISTORY - 1) * H, HISTORY)
    weather_df = make_weather(taxi_df["date"].min(), first_day)
    holiday_df = make_holiday(taxi_df["date"].min(), first_day)
    store(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi_df)
    store(repo, weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather_df)
    store(repo, holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday_df)

    model, features = train_model(taxi_df, weather_df, holiday_df)
    model_path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "features": features}, model_path)

    def make(horizon=HORIZON, model_path=model_path, weather_future=None):
        config = ForecastConfig(
            horizon=horizon, model_path=model_path, repo=repo, target=TARGET,
            exog_sources=exog_sources(weather_future or FakeWeatherFuture()),
            date_field="date", time_field="time", target_field="Y", pred_field="Y_pred",
        )
        return ForecastPipeline(config)

    return {"make": make, "now": now, "last": last, "first_day": first_day,
            "taxi": taxi_df, "weather": weather_df, "holiday": holiday_df,
            "model": model, "features": features, "tmp_path": tmp_path}


# cut_interval -----------------------------------------------------------------
def test_cut_interval():
    a, b = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-01-01 10:00")
    left, right = cut_interval(P.closed(a, b), a + 4 * H, H)
    assert left == P.closed(a, a + 4 * H)
    assert right == P.closed(a + 5 * H, b)


def test_cut_interval_outside():
    a, b = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05")
    left, right = cut_interval(P.closed(a, b), b + D, D)
    assert left == P.closed(a, b) and right.empty


# RUN --------------------------------------------------------------------------
def test_run_covers_last_to_now_plus_horizon(setup):
    pipeline = setup["make"]()
    ctx = pipeline.run()
    expected = pd.date_range(setup["last"] + H, setup["now"] + HORIZON * H, freq="h")

    assert ctx.forecasted["time"].tolist() == list(expected)
    assert len(ctx.forecasted) == GAP + HORIZON
    assert ctx.forecasted["Y_pred"].dtype.kind == "i"
    assert (ctx.forecasted["Y_pred"] >= 0).all()
    assert ctx.error is None and pipeline.done
    assert not np.isnan(ctx.X).any()                         # every lag column was filled


def test_run_context(setup):
    ctx = setup["make"]().run()
    n = taxi.HISTORY_HOURS
    assert ctx.last == setup["last"] and ctx.now == setup["now"]
    assert ctx.history_interval == P.closed(setup["last"] - (n - 1) * H, setup["last"])
    assert ctx.forecast_interval == P.openclosed(setup["last"], setup["now"] + HORIZON * H)
    assert ctx.first == n and len(ctx.y) == n + GAP + HORIZON
    np.testing.assert_array_equal(ctx.y[:n], setup["taxi"]["Y"].to_numpy(dtype=float)[-n:])
    assert ctx.start_time <= ctx.end_time


def test_recursive_forecast_matches_reference(setup):
    '''
    Reference computed independently: put the predictions back into the series as Y, recompute every
    feature with the training functions (lags_compute + calendar + exog), and predict each future hour.
    Each lag only reads earlier hours, so this must reproduce the recursive loop.
    '''
    pipeline = setup["make"]()
    ctx = pipeline.run()

    future = ctx.forecasted.rename(columns={"time": "date", "Y_pred": "Y"})
    series = pd.concat([setup["taxi"], future], ignore_index=True)
    features = taxi.lags_compute(taxi.calendar_features(series)).merge(ctx.exog, on="date", how="left")
    rows = features[features["time"] > setup["last"]]
    reference = np.clip(np.round(setup["model"].predict(rows[setup["features"]])), 0, None).astype(int)

    np.testing.assert_array_equal(ctx.forecasted["Y_pred"].to_numpy(), reference)


def test_predict_next_one_hour_at_a_time(setup):
    expected = setup["make"]().run().forecasted

    pipeline = setup["make"]()
    pipeline.load_model(); pipeline.ingest_target(); pipeline.ingest_exog(); pipeline.build_matrix()
    steps = []
    while not pipeline.done:
        steps.append(pipeline.predict_next())

    assert [t for t, _ in steps] == expected["time"].tolist()
    assert [y for _, y in steps] == expected["Y_pred"].tolist()
    with pytest.raises(StopIteration):
        pipeline.predict_next()


def test_upcoming(setup):
    pipeline = setup["make"]()
    pipeline.run()
    upcoming = pipeline.upcoming()
    assert upcoming["time"].min() == setup["now"]
    assert len(upcoming) == HORIZON + 1                      # now .. now + horizon


# EXOG -------------------------------------------------------------------------
def test_exog_stored_days_then_future(setup):
    '''Stored weather covers the first forecast day; the future fetcher is asked only for the days after it.'''
    fake = FakeWeatherFuture()
    pipeline = setup["make"](weather_future=fake)
    ctx = pipeline.run()

    last_day = (setup["now"] + HORIZON * H).normalize()
    assert fake.calls == [P.closed(setup["first_day"] + D, last_day)]
    assert ctx.exog["date"].tolist() == list(pd.date_range(setup["first_day"], last_day, freq="D"))
    stored_tmax = setup["weather"].set_index("date").loc[setup["first_day"], "tmax"]
    assert ctx.exog.set_index("date").loc[setup["first_day"], "tmax"] == stored_tmax


def test_exog_missing_day_raises(setup):
    last_day = (setup["now"] + HORIZON * H).normalize()
    pipeline = setup["make"](weather_future=FakeWeatherFuture(skip_day=last_day))
    pipeline.load_model(); pipeline.ingest_target()
    with pytest.raises(ValueError):
        pipeline.ingest_exog()


# ERRORS -----------------------------------------------------------------------
def test_load_model_rejects_direct_model(setup):
    path = setup["tmp_path"] / "direct.joblib"
    joblib.dump({"model": setup["model"], "features": setup["features"], "direct": True}, path)
    with pytest.raises(ValueError, match="direct model"):
        setup["make"](model_path=path).load_model()


def test_load_model_rejects_model_without_lags(setup):
    path = setup["tmp_path"] / "nolags.joblib"
    features = [f for f in setup["features"] if f not in taxi.LAG_COLS]
    joblib.dump({"model": setup["model"], "features": features}, path)
    with pytest.raises(ValueError, match="not trained with"):
        setup["make"](model_path=path).load_model()


def test_build_matrix_rejects_unknown_feature(setup):
    model, features = train_model(setup["taxi"], setup["weather"], setup["holiday"], extra_feature=True)
    path = setup["tmp_path"] / "extra.joblib"
    joblib.dump({"model": model, "features": features}, path)

    pipeline = setup["make"](model_path=path)
    pipeline.load_model(); pipeline.ingest_target(); pipeline.ingest_exog()
    with pytest.raises(ValueError, match="not_in_exog"):
        pipeline.build_matrix()


def test_ingest_target_nothing_to_forecast(repo, tmp_path):
    '''History already reaches past now + horizon.'''
    now = pd.Timestamp.now().floor("h")
    store(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, make_taxi(now - 400 * H, 420))
    config = ForecastConfig(horizon=2, model_path=tmp_path / "unused.joblib", repo=repo, target=TARGET,
                            exog_sources=[], date_field="date", time_field="time",
                            target_field="Y", pred_field="Y_pred")
    with pytest.raises(ValueError, match="nothing to forecast"):
        ForecastPipeline(config).ingest_target()


def test_ingest_target_history_too_short(repo, tmp_path):
    now = pd.Timestamp.now().floor("h")
    store(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, make_taxi(now - 100 * H, 100))
    config = ForecastConfig(horizon=2, model_path=tmp_path / "unused.joblib", repo=repo, target=TARGET,
                            exog_sources=[], date_field="date", time_field="time",
                            target_field="Y", pred_field="Y_pred")
    with pytest.raises(ValueError, match="need 336"):
        ForecastPipeline(config).ingest_target()


def test_run_records_error(setup):
    pipeline = setup["make"](model_path=setup["tmp_path"] / "missing.joblib")
    with pytest.raises(FileNotFoundError):
        pipeline.run()
    assert isinstance(pipeline.context.error, FileNotFoundError)
