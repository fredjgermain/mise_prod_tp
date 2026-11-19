
# python src/training_orchestration.py 

import sys
import json
import joblib
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
import tyro

import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday

from training.pipeline import TrainerPipeline, TrainerConfig
from common.infra.local_repository import LocalRepository 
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

FEATURE_SOURCES = [
    (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi.taxi_features),
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_features),
    (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday.holiday_features),
]


@dataclass
class TrainCliDto:
    start:datetime | None = None
    end:datetime | None = None
    split: datetime | None = None
    test_years:datetime = 1 
    param:dict = field(default_factory=lambda: DEFAULT_PARAMS)
    model_out:Path = field(default_factory=lambda: MODEL_OUTPUT)
    metrics_out:Path = field(default_factory=lambda: METRIC_OUTPUT)
    db: Path = DEFAULT_DB                                   # from common.cli



def main(argv: list[str] | None = None) -> int: 
    args = tyro.cli(TrainCliDto) 

    repo = LocalRepository(str(args.db)) 
    config = TrainerConfig( 
        start=args.start, end=args.end, split=args.split, test_years=args.test_years, 

        time_field='time', pred='Y_pred', target='Y', 
        params=DEFAULT_PARAMS, sources=FEATURE_SOURCES, repo=repo) 
    
    trainer = TrainerPipeline(config) 

    # wrangling 
    trainer.wrangle_split() 

    # training
    model = trainer.train() 
    # store model 
    if MODEL_OUTPUT: 
        MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True) 
        joblib.dump({
            "model": model, 
            "features": trainer.context.features, 
            "params": trainer.config.params, 
            "split_time": trainer.config.split}, MODEL_OUTPUT) 

    # evaluation 
    metrics = trainer.eval() | {
        "split_time": trainer.config.split.isoformat(), 
        "n_train": len(trainer.context.trainset), 
        "params": trainer.config.params, 
    }
    print(json.dumps(metrics, indent=2))

    # store metrics 
    if METRIC_OUTPUT: 
        METRIC_OUTPUT.parent.mkdir(parents=True, exist_ok=True) 
        METRIC_OUTPUT.write_text(json.dumps(metrics, indent=2)) 


    print(metrics) 
    return 0 



if __name__ == "__main__":
    sys.exit(main())






