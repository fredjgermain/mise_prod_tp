import numpy as np 
import pandas as pd 
from dataclasses import dataclass 
from typing import Callable, Any 
from xgboost import XGBRegressor 



def generate_Y(A:np.ndarray, initial=10):
    Y = np.zeros(A.shape[0] + 1)
    Y[0] = initial

    for i in range(A.shape[0]):
        Y[i + 1] = np.mean(A[i]) + Y[i]

    return Y 



def predict(X:np.ndarray): 
    return X[:, 0] + np.mean(X[:, 1:], axis=1) 



class MockModel: 

    def __init__(self, params:dict): 
        pass

    def fit(self, X, Y) -> 'MockModel': 
        return self 

    def predict(self, X:pd.DataFrame): 
        return predict(X)
        #return [np.random.randint(0, 100) for _ in range(X.shape[0])] 



class Forecaster: 
    def __init__(self, lag_func:Callable[[np.ndarray], np.ndarray]): 
        self.Y_fore = np.array([]) 
        self.lag_func:Callable[[np.ndarray], np.ndarray] = lag_func 

    def forecast(self, model:MockModel, Y_past:np.ndarray, X_future:np.ndarray) -> np.ndarray: # returns predicted values 
        forecasted = np.array([]) 
        a = len(forecasted) 
        while a < len(X_future): 
            a = len(forecasted) 
            _lags = self.lag_func( np.append(Y_past, forecasted) ) 
            b = min(a + len(_lags), len(X_future)) 
            if a < len(X_future): 
                _X_future = X_future[a:b] 
                _X_lagged = np.hstack((_lags, _X_future)) 
                y_pred = model.predict(_X_lagged) 

                forecasted = np.append(forecasted, y_pred) 
        return forecasted 


rng = np.random.default_rng(42) 
X = rng.integers(0, 101, size=(10, 5)) 

#print(X) 
#print(X_future) 
Y = np.round(generate_Y(X)) 
print(Y) 
#print( Y.shape ) 



def lag_func(Y:np.ndarray) -> np.ndarray: 
    SHORT_LAGS = [1] 
    values = [Y[-lag] for lag in SHORT_LAGS] 
    return np.array([values], dtype=float) 

X_future = rng.integers(0, 101, size=(10, 5)) 
model = MockModel({}) 
forecaster = Forecaster(lag_func=lag_func)
Y_fore = forecaster.forecast(model, Y, X_future) 
#Y_fore = forecast( model, X_future=X_future, Y_past=Y ) 
print(Y_fore) 


# past_Y = Y.copy() 
# forecasted_Y = np.array([]) 
# a = len(forecasted_Y) 
# while a < len(X_future): 
#     a = len(forecasted_Y) 
#     _lags = lag_func( np.append(Y, forecasted_Y) ) 
#     b = min(a + len(_lags), len(X_future)) 
#     if a < len(X_future): 
#         _X_future = X_future[a:b] 
#         _X_lagged = np.hstack((_lags, _X_future)) 
#         # concat lags and _X_future 
#         y_pred = predict(_X_lagged) 

#         forecasted_Y = np.append(forecasted_Y, y_pred) 
#         print(forecasted_Y)


# SHORT_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168]
# ROLLING_DAYS = [7, 14]
# EWM_SPAN = 24

# # every column lags_compute writes, in a fixed order (lags_at returns its values in this order)
# LAG_COLS = (
#     [f'lag_{lag}' for lag in SHORT_LAGS]
#     + [f'rolling_{d}d_{stat}' for d in ROLLING_DAYS for stat in ('mean', 'std')]
#     + ['lag_168_diff', 'ewm_24h']
# )

# # hours of history needed before an hour for its lag features to be complete:
# # rolling_14d on Y.shift(1) reads the 336 hours before it
# HISTORY_HOURS = max(ROLLING_DAYS) * 24
# _EWM_ALPHA = 2 / (EWM_SPAN + 1)
# _EWM_WEIGHTS = (1 - _EWM_ALPHA) ** np.arange(HISTORY_HOURS)[::-1]


# def lags_at(y: np.ndarray, i: int) -> np.ndarray:
#     '''
#     LAG_COLS values for position i, read from y[:i] only. Same values as lags_compute gives for row i.
#     Needs i >= HISTORY_HOURS.
#     '''
#     if i < HISTORY_HOURS:
#         raise ValueError(f"lags_at: position {i} has fewer than {HISTORY_HOURS} hours before it")

#     values = [y[i - lag] for lag in SHORT_LAGS]
#     for d in ROLLING_DAYS:
#         window = y[i - d * 24 : i]
#         values += [window.mean(), window.std(ddof=1)]    # ddof=1, as pandas rolling std
#     values.append(y[i - 168] - y[i - 1])                 # lag_168_diff
#     past = y[i - HISTORY_HOURS : i]
#     values.append((_EWM_WEIGHTS * past).sum() / _EWM_WEIGHTS.sum())     # ewm_24h
#     return np.array(values, dtype=float) 

#forecaster = Forecaster(Y, lag_func) 


