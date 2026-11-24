'''training/: TrainerPipeline on synthetic curated tables (temporary database, small XGBoost).'''
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

import common.domain.holiday as holiday
import common.domain.taxi as taxi
import common.domain.weather as weather
from training.pipeline import TrainerConfig, TrainerPipeline
from conftest import make_taxi, store

SOURCES = [
    (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi.taxi_features),
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_features),
    (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday.holiday_features),
]
PARAMS = {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.3}
SPLIT = pd.Timestamp("2026-02-15")


def make_trainer(repo, **overrides) -> TrainerPipeline:
    config = dict(start=None, end=None, split=SPLIT, test_years=1, params=PARAMS,
                  time_field="time", target="Y", pred="Y_pred", repo=repo, sources=SOURCES)
    return TrainerPipeline(TrainerConfig(**(config | overrides)))


@pytest.fixture
def trained(curated_repo):
    repo, _ = curated_repo
    trainer = make_trainer(repo)
    trainer.wrangle_split()
    trainer.train()
    return trainer


# WRANGLE / SPLIT --------------------------------------------------------------
def test_wrangle_split_at_split_time(curated_repo):
    repo, taxi_df = curated_repo
    trainer = make_trainer(repo)
    trainer.wrangle_split()
    ctx = trainer.context

    assert ctx.trainset["time"].max() < SPLIT <= ctx.testset["time"].min()
    assert len(ctx.trainset) + len(ctx.testset) == len(taxi_df) - taxi.HISTORY_HOURS   # rows with complete lags
    assert ctx.testset["time"].max() == taxi_df["date"].max()


def test_wrangle_split_features(curated_repo):
    repo, _ = curated_repo
    trainer = make_trainer(repo)
    trainer.wrangle_split()
    features = trainer.context.features

    assert not {"Y", "time", "date"} & set(features)
    assert set(taxi.LAG_COLS) <= set(features)
    assert {"tmax", "fog", "holiday_christmas_day"} <= set(features)
    assert not trainer.context.trainset[features].isna().any().any()     # every day has weather and holidays


def test_wrangle_split_default_split_is_test_years_before_last(curated_repo):
    repo, taxi_df = curated_repo
    trainer = make_trainer(repo, split=None)
    trainer.wrangle_split()
    expected = (taxi_df["date"].max() - pd.DateOffset(years=1)).normalize()
    assert trainer.config.split == expected                 # stored for the orchestration


def test_wrangle_split_start_end(curated_repo):
    repo, _ = curated_repo
    start, end = pd.Timestamp("2026-01-20"), pd.Timestamp("2026-02-20 23:00")
    trainer = make_trainer(repo, start=start, end=end)
    trainer.wrangle_split()
    times = pd.concat([trainer.context.trainset["time"], trainer.context.testset["time"]])
    assert times.min() >= start and times.max() <= end


def test_wrangle_split_rejects_invalid_curated(repo):
    store(repo, taxi.CURATED_TABLE, taxi.TaxiCuratedSchema,
          make_taxi("2026-01-01", 500).drop(index=100))      # a missing hour
    trainer = make_trainer(repo, sources=SOURCES[:1])
    with pytest.raises(ValueError, match="validation failed"):
        trainer.wrangle_split()


# TRAIN ------------------------------------------------------------------------
def test_train(trained):
    model = trained.context.model
    assert isinstance(model, XGBRegressor)
    assert model.get_params()["n_estimators"] == PARAMS["n_estimators"]
    assert list(model.get_booster().feature_names) == trained.context.features
    assert trained.context.start_time <= trained.context.end_time


def test_train_empty_trainset_raises(curated_repo):
    '''Default split: 1 year before the last hour, before the 60 days of data -> empty train set.'''
    repo, _ = curated_repo
    trainer = make_trainer(repo, split=None)
    trainer.wrangle_split()
    assert trainer.context.trainset.empty
    with pytest.raises(ValueError, match="train=0 rows"):
        trainer.train()


# EVAL -------------------------------------------------------------------------
def test_eval_metrics(trained):
    metrics = trained.eval()
    assert {"n", "mae", "rmse", "mae_pct", "rmse_pct", "r2", "residual_mean", "residual_std",
            "residual_min", "residual_max", "ljung_box_p_lag24"} <= set(metrics)
    assert metrics["n"] == len(trained.context.testset)
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["rmse"] >= metrics["mae"] >= 0
    assert metrics["mae_pct"] == pytest.approx(metrics["mae"] / trained.context.testset["Y"].mean())


def test_eval_learns_the_daily_pattern(trained):
    '''Synthetic data = daily sine + noise: even a small model explains most of it.'''
    assert trained.eval()["r2"] > 0.7
