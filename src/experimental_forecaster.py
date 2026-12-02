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

