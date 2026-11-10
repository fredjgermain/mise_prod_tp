import uuid
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime
import pandera.pandas as pa
from typing import Callable 

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import acorr_ljungbox
from xgboost import XGBRegressor

from common.app.ports import IRepository 
from common.utils import schema_validations, split_dataset 

from training.context import TrainerContext
from training.config import TrainerConfig



class TrainerPipeline:
    def __init__(self, config:TrainerConfig): 
        self.config = config 
        self.context = TrainerContext(run_id=str(uuid.uuid4())) 


    def _load_featured(self, repo: IRepository) -> pd.DataFrame:
        '''Read, validate and featurize each curated table, then merge them on the normalized "date".'''
        featured = pd.DataFrame()
        for table, schema, features in self.config.sources:
            df = pd.DataFrame(repo.read(table))
            df = df.sort_values("date").reset_index(drop=True) # SQL cannot guarantee sorting 
            invalids = schema_validations(df, schema)
            if not invalids.empty:
                raise ValueError(f"{table}: pre-wrangling validation failed ({len(invalids)} failure(s))")
            featured = features(df) if featured.empty else pd.merge(featured, features(df), on="date", how="left")
        return featured


    def wrangle_split(self): 
        start, end = self.config.start, self.config.end 
        target, tf = self.config.target, self.config.time_field 

        featured = self._load_featured(self.config.repo) 
        if self.config.start is not None: 
            featured = featured[featured[tf] >= start] 
        if end is not None: 
            featured = featured[featured[tf] <= end] 

        last = featured["date"].max() 
        split = self.config.split or (last - pd.DateOffset(years=self.config.test_years)).normalize() 
        trainset, testset = split_dataset(featured, split) 
        features = [c for c in trainset.columns if c not in [target, tf, "date"]] 

        # update context 
        self.context.trainset = trainset 
        self.context.testset = testset 
        self.context.features = features 
        self.split = split 


    def train(self) -> XGBRegressor: 
        self.context.start_time = datetime.now() 
        trainset = self.context.trainset 
        if trainset.empty: 
            raise ValueError(f"split at leaves train={len(trainset)} rows") # Raise training error 

        X = trainset[self.context.features] 
        Y = trainset[self.config.target] 

        # update context 
        self.context.model = XGBRegressor(**self.config.params).fit(X, Y) 
        self.context.end_time = datetime.now() 
        return self.context.model 


    def eval(self) -> dict: 
        boxlag = self.config.ljung_box_lag 
        tf, target, pred = self.config.time_field, self.config.target, self.config.pred 

        model = self.context.model 
        testset = self.context.testset 
        features = self.context.features 

        predicted = testset[[tf, target]].copy()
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
