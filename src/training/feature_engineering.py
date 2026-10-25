from datetime import datetime

import numpy as np
import pandas as pd


def split(featured: pd.DataFrame, split_time: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Split an already-featured frame at split_time.

    Feature engineering must run over the whole series *before* this, not on each side
    separately: the lag and rolling features reach back up to 336 hours, so a test set built
    on its own has no history for its first two weeks and silently loses those rows to
    dropna(). Splitting afterwards lets test rows use real observed history, which is what
    would be known at prediction time anyway — the features only ever look backwards.
    '''
    train = featured[featured['time'] < split_time].copy()
    test = featured[featured['time'] >= split_time].copy()
    return train, test


def feature_engineering(df_taxi:pd.DataFrame, df_weather:pd.DataFrame, df_holiday:pd.DataFrame) -> pd.DataFrame: 
  '''
  Applies complete feature engineering 
  '''

  Y_name = 'Y' 
  df = df_taxi.copy() 
  df['time'] = df['date'] 
  df['hour'] = df['date'].dt.hour 
  df['month'] = df['date'].dt.month 
  df['date'] = df['date'].dt.normalize() 
  df['dayofweek'] = df['date'].dt.dayofweek 
  
  df_holiday = pd.get_dummies(df_holiday, columns=['holiday'], drop_first=True, dtype=int).copy() 
  holiday_dummies = [ c for c in df_holiday.columns if str(c).startswith('holiday_') ]
  
  # Merge weather 
  df = pd.merge(df, df_weather, on='date', how='left')
  df = pd.merge(df, df_holiday, on='date', how='left')
  df = df.drop(columns='date')
  # Merge holiday 
  df[holiday_dummies] = df[holiday_dummies].fillna(0) # Fill with 0 where holiday might not match 
  
  # Time features (keep these)
  df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
  df['is_rush_morning'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
  df['is_rush_evening'] = ((df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
  df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
  df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

  # Core lags ONLY (don't add 4,5,7,8,9)
  for lag in [1, 2, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168]:
      df[f'lag_{lag}'] = df[Y_name].shift(lag)

  # Fewer rolling windows (pick the best performers)
  # Add day-of-week rolling features
  for window in [7, 14]:  # 7 days, 14 days in hours
      window_hours = window * 24
      df[f'rolling_{window}d_mean'] = df[Y_name].shift(1).rolling(window_hours).mean()
      df[f'rolling_{window}d_std'] = df[Y_name].shift(1).rolling(window_hours).std()

  # Explicitly encode "same hour last week"
  df['lag_168_diff'] = df['lag_168'] - df['lag_1']  # Week-over-week change

  # Just one EWM
  df['ewm_24h'] = df[Y_name].shift(1).ewm(span=24).mean()

  # Encode categoricals over fixed category sets, so the columns do not depend on which
  # values the frame happens to contain. Without this, a short forecast window covering only
  # June drops month_6 as the reference category and emits no month column at all — leaving
  # every month dummy at 0, which the model reads as January. Training data spans every
  # category, so this changes nothing there; it only matters for forecasting.
  df['month'] = pd.Categorical(df['month'], categories=range(1, 13))
  df['hour'] = pd.Categorical(df['hour'], categories=range(24))
  df['dayofweek'] = pd.Categorical(df['dayofweek'], categories=range(7))

  df = pd.get_dummies(df, columns=['month'], drop_first=True, dtype=int)
  df = pd.get_dummies(df, columns=['hour'], drop_first=True, dtype=int)
  df = pd.get_dummies(df, columns=['dayofweek'], drop_first=True, dtype=int)

  #separate features and target then re-concatenate 
  df_features = df.drop(columns=[Y_name]).dropna() # drop null features 
  df_target = df[[Y_name]].loc[df_features.index] # keep nulls to predict 
  df = pd.concat([df_target, df_features], axis=1).reset_index(drop=True) 
  return df
