
# python src/training.py 

import sys
import json
import joblib
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
import tyro

from xgboost import XGBRegressor

from common.ingestor import Ingestor 
from domain.sources import TAXI_SOURCE, WEATHER_SOURCE, HOLIDAY_SOURCE 
from domain.feature_engineering import features_engineering, TARGET, TIME_FIELD 
from common.model_func import split_dataset, eval 
from init_db import DEFAULT_DB 


# train 
DEFAULT_PARAMS = {
    "max_depth": 8,
    "learning_rate": 0.03,
    "n_estimators": 700,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 7,
}


# -model-out ..\data\model.joblib --metrics-out ..\data\metrics.json
MODEL_OUTPUT = Path(__file__).parent.parent / "artifacts" / "model.joblib"
METRIC_OUTPUT = Path(__file__).parent.parent / "artifacts" / "metrics.json"


@dataclass
class TrainCliDto:
    start:datetime | None = None
    end:datetime | None = None
    split: datetime | None = None
    #test_years:datetime = 1 
    param:dict = field(default_factory=lambda: DEFAULT_PARAMS)
    #model_out:Path = field(default_factory=lambda: MODEL_OUTPUT)
    #metrics_out:Path = field(default_factory=lambda: METRIC_OUTPUT)
    #db: Path = DEFAULT_DB                                   # from common.cli



def main(argv: list[str] | None = None) -> int: 
    args = tyro.cli(TrainCliDto) 


    # Ingestion -------------------------------------------
    #today = pd.Timestamp.today().normalize() 
    dft, train_interval = Ingestor(DEFAULT_DB, TAXI_SOURCE).ingest_curated() 
    dfw, _ = Ingestor(DEFAULT_DB, WEATHER_SOURCE).ingest_curated() 
    dfh, _ = Ingestor(DEFAULT_DB, HOLIDAY_SOURCE).ingest_curated() 

    dffeat, features = features_engineering(train_interval, dft, dfw, dfh) 
    trainset, testset, split = split_dataset(dffeat, TIME_FIELD, args.split) 

   
    # Training --------------------------------------------
    X = trainset[features] 
    Y = trainset[TARGET] 
    params=DEFAULT_PARAMS 
    model = XGBRegressor(**params).fit(X, Y) 

    if MODEL_OUTPUT: 
        MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True) 
        joblib.dump({ 
            "model": model, 
            "features": features, 
            "params": params, 
            "split_time": split.isoformat()}, MODEL_OUTPUT) 


    # Evaluation ------------------------------------------
    metrics = eval(model, testset, features, time_field=TIME_FIELD, target=TARGET) | {
        "split_time": split.isoformat(), 
        "n_train": len(trainset), 
        "params": params, 
    }
    print(json.dumps(metrics, indent=2))

    # store metrics 
    if METRIC_OUTPUT: 
        METRIC_OUTPUT.parent.mkdir(parents=True, exist_ok=True) 
        METRIC_OUTPUT.write_text(json.dumps(metrics, indent=2)) 

    return 0 



if __name__ == "__main__":
    sys.exit(main())
