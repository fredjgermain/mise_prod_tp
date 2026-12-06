'''common/model_func.py: split_dataset, eval, forecast (recursive), load_model.'''
import joblib
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from common.model_func import eval, forecast, load_model, split_dataset

T0 = pd.Timestamp("2024-01-01")


def hourly(n: int) -> pd.DataFrame:
    return pd.DataFrame({"time": pd.date_range(T0, periods=n, freq="h"), "Y": np.arange(n, dtype=float)})


# split_dataset ----------------------------------------------------------------
def test_split_dataset_default_one_year_before_last():
    df = hourly(24 * 500)
    train, test, split = split_dataset(df, "time")
    assert split == (df["time"].max() - pd.DateOffset(years=1)).normalize()
    assert train["time"].max() < split <= test["time"].min()
    assert len(train) + len(test) == len(df)


def test_split_dataset_explicit_split():
    df = hourly(48)
    train, test, split = split_dataset(df, "time", T0 + pd.Timedelta(hours=10))
    assert len(train) == 10 and len(test) == 38 and split == T0 + pd.Timedelta(hours=10)


# eval -------------------------------------------------------------------------
class Fixed:
    '''Model that predicts y + offset (needs the "truth" column as its only feature).'''
    def __init__(self, offset: float = 0.0):
        self.offset = offset

    def predict(self, X):
        return np.asarray(X)[:, 0] + self.offset


def test_eval_perfect_model():
    test = hourly(100)
    test["truth"] = test["Y"]
    m = eval(Fixed(), test, ["truth"])
    assert m["n"] == 100 and m["mae"] == 0 and m["rmse"] == 0 and m["r2"] == 1
    assert "ljung_box_p_lag24" not in m or np.isnan(m["ljung_box_p_lag24"]) or m["ljung_box_p_lag24"] >= 0


def test_eval_constant_offset():
    test = hourly(100)
    test["truth"] = test["Y"] + 1                                   # Y from 0: mean 49.5
    m = eval(Fixed(1.0), test, ["truth"])
    assert m["mae"] == pytest.approx(2.0) and m["residual_mean"] == pytest.approx(-2.0)
    assert m["mae_pct"] == pytest.approx(2.0 / 49.5)


def test_eval_ljung_box_only_with_enough_rows():
    small = hourly(10)
    small["truth"] = small["Y"]
    assert "ljung_box_p_lag24" not in eval(Fixed(0.5), small, ["truth"])
    big = hourly(200)
    big["truth"] = big["Y"] + np.random.default_rng(0).normal(0, 1, 200)
    assert 0 <= eval(Fixed(), big, ["truth"])["ljung_box_p_lag24"] <= 1


# forecast ---------------------------------------------------------------------
class SumModel:
    '''prediction = sum of the row (lags + exog), so the recursion is visible in the output.'''
    def predict(self, X):
        return np.asarray(X).sum(axis=1)


def last_value(y: np.ndarray) -> np.ndarray:
    return np.array([[y[-1]]])                                      # one lag: the previous value


def test_forecast_length_and_recursion():
    X_future = np.ones((5, 1))                                      # exog = 1 every hour
    y = forecast(SumModel(), last_value, np.array([10.0]), X_future)
    assert y.tolist() == [11, 12, 13, 14, 15]                       # each step reads the previous prediction


def test_forecast_empty_future():
    assert len(forecast(SumModel(), last_value, np.array([1.0]), np.empty((0, 1)))) == 0


def test_forecast_does_not_modify_history():
    past = np.array([1.0, 2.0])
    forecast(SumModel(), last_value, past, np.zeros((3, 1)))
    assert past.tolist() == [1.0, 2.0]


# load_model -------------------------------------------------------------------
def test_load_model_roundtrip(tmp_path):
    model = XGBRegressor(n_estimators=2).fit(np.arange(10).reshape(-1, 1), np.arange(10))
    joblib.dump({"model": model, "features": ["x"]}, tmp_path / "m.joblib")
    loaded, features = load_model(tmp_path / "m.joblib")
    assert features == ["x"] and len(loaded.predict(np.zeros((1, 1)))) == 1


def test_load_model_rejects_direct(tmp_path):
    joblib.dump({"model": None, "features": [], "direct": True}, tmp_path / "m.joblib")
    with pytest.raises(ValueError, match="direct"):
        load_model(tmp_path / "m.joblib")
