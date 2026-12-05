import numpy as np
import pandas as pd 
import joblib
from datetime import datetime
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import acorr_ljungbox

from common.source import LagFunc



# training functions --------------------------------------
def split_dataset(dffeatured:pd.DataFrame, time_field:str, split:datetime=None): 
    last = dffeatured[time_field].max() 
    split = split or (last - pd.DateOffset(years=1)).normalize() # by default split at -1 year
    
    trainset = dffeatured[dffeatured['time'] < split].copy() 
    testset = dffeatured[dffeatured['time'] >= split].copy() 
    return trainset, testset, split 


def eval(model:XGBRegressor, testset:pd.DataFrame, features:list[str], time_field:str = 'time', target:str = 'Y', pred:str = 'Y_pred', boxlag:int = 24) -> dict: 
    predicted = testset[[time_field, target]].copy()
    predicted[pred] = model.predict(testset[features])
    residuals = predicted[target] - predicted[pred]

    mae = mean_absolute_error(predicted[target], predicted[pred])
    rmse = np.sqrt(mean_squared_error(predicted[target], predicted[pred]))
    mean_y = predicted[target].mean()
    metrics = {
        "n": len(predicted),
        "mae": float(mae),
        "rmse": float(rmse),
        # Scaled by mean demand, so the error stays comparable as ridership drifts.
        "mae_pct": float(mae / mean_y),
        "rmse_pct": float(rmse / mean_y),
        "r2": float(r2_score(predicted[target], predicted[pred])),
        "residual_mean": float(residuals.mean()),
        "residual_std": float(residuals.std()),
        "residual_min": float(residuals.min()),
        "residual_max": float(residuals.max()),
    }

    # Autocorrelation left in the residuals means predictable structure the model missed.
    if len(residuals) > boxlag:
        lb = acorr_ljungbox(residuals, lags=[boxlag], return_df=True)
        metrics[f"ljung_box_p_lag{boxlag}"] = float(lb["lb_pvalue"].iloc[0])
    return metrics


# Forecasting functions -----------------------------------
def forecast(model:XGBRegressor, lag_func:LagFunc, Y_past:np.ndarray, X_future:np.ndarray) -> np.ndarray: # returns predicted values 
    forecasted = np.array([]) 
    a = len(forecasted) 
    while a < len(X_future): 
        a = len(forecasted) 
        _lags = lag_func( np.append(Y_past, forecasted) ) 
        b = min(a + len(_lags), len(X_future)) 
        if a < len(X_future): 
            _X_future = X_future[a:b] 
            _X_lagged = np.hstack((_lags, _X_future)) 
            y_pred = model.predict(_X_lagged) 

            forecasted = np.append(forecasted, y_pred) 
    return forecasted 


# Load model ----------------------------------------------
def load_model(model_path:str) -> tuple[XGBRegressor, list[str]]:
    '''Load model'''
    saved = joblib.load(model_path)
    if saved.get("direct", False):
        raise ValueError(f"{model_path}: direct model, this pipeline is recursive")
    model = saved["model"]
    features = saved['features']
    return model, features 
