import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
import tyro

import joblib                                   # installed with scikit-learn
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import acorr_ljungbox
from xgboost import XGBRegressor

from common.cli import add_db_arg, date_arg, DEFAULT_DB
from common.features import load_featured
from common.app.ports import IRepository
from common.infra.local_repository import LocalRepository
from common.utils import split_dataset

TARGET, PRED, TIME = "Y", "Y_pred", "time"
LJUNG_BOX_LAG = 24                              # unchanged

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


def evaluate(model: XGBRegressor, test: pd.DataFrame, features: list[str]) -> dict:
    predicted = test[[TIME, TARGET]].copy()
    predicted[PRED] = model.predict(test[features])
    residuals = predicted[TARGET] - predicted[PRED]

    mae = mean_absolute_error(predicted[TARGET], predicted[PRED])
    rmse = np.sqrt(mean_squared_error(predicted[TARGET], predicted[PRED]))
    mean_y = predicted[TARGET].mean()
    metrics = {
        "n": len(predicted),
        "mae": float(mae),
        "rmse": float(rmse),
        # Scaled by mean demand, so the error stays comparable as ridership drifts.
        "mae_pct": float(mae / mean_y),
        "rmse_pct": float(rmse / mean_y),
        "r2": float(r2_score(predicted[TARGET], predicted[PRED])),
        "residual_mean": float(residuals.mean()),
        "residual_std": float(residuals.std()),
        "residual_min": float(residuals.min()),
        "residual_max": float(residuals.max()),
    }


    # Autocorrelation left in the residuals means predictable structure the model missed.
    if len(residuals) > LJUNG_BOX_LAG:
        lb = acorr_ljungbox(residuals, lags=[LJUNG_BOX_LAG], return_df=True)
        metrics[f"ljung_box_p_lag{LJUNG_BOX_LAG}"] = float(lb["lb_pvalue"].iloc[0])
    return metrics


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


def prep_data(repo:IRepository, start, end, test_years, split):
    featured = load_featured(repo)
    if start is not None:
        featured = featured[featured[TIME] >= start]
    if end is not None:
        featured = featured[featured[TIME] <= end]

    last = featured["date"].max()
    split = split or (last - pd.DateOffset(years=test_years)).normalize()
    train, test = split_dataset(featured, split) 
    return train, test, split 



def main(argv: list[str] | None = None) -> int: 
    args = tyro.cli(TrainCliDto) 

    repo = LocalRepository(str(args.db))
    start, end, split, test_years = args.start, args.end, args.split, args.test_years 

    # Features engineering and split 
    trainset, testset, split_time = prep_data(repo, start, end, test_years, split) 

    # ERROR IF TRAINSET OR TESTSET ARE EMPTY 
    # Features first, over the whole history, then restrict: lags keep their real history.
    # if trainset.empty or testset.empty:
    #     parser.error(f"split at {args.split.date()} leaves train={len(trainset)} rows, test={len(testset)} rows")

    # Training -----------------
    features = [c for c in trainset.columns if c not in [TARGET, TIME, "date"]]
    params = DEFAULT_PARAMS | dict(args.param)
    model = XGBRegressor(**params).fit(trainset[features], trainset[TARGET])

    # store model 
    if MODEL_OUTPUT: 
        MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True) 
        joblib.dump({"model": model, "features": features, "params": params, 
                     "split_time": args.split}, MODEL_OUTPUT) 

    # Evaluation ---------------
    metrics = evaluate(model, testset, features) | {
        "split_time": split_time.isoformat(), "n_train": len(trainset), "params": params,
    }
    print(json.dumps(metrics, indent=2))

    # store metrics 
    if METRIC_OUTPUT: 
        METRIC_OUTPUT.parent.mkdir(parents=True, exist_ok=True) 
        METRIC_OUTPUT.write_text(json.dumps(metrics, indent=2)) 
    return 0 



if __name__ == "__main__":
    sys.exit(main())





# def main(argv: list[str] | None = None) -> int:
#     parser, args = parse_args(argv)
#     args = TrainArgs.from_cli(argv)

#     repo = LocalRepository(str(args.db))
#     start, end, split, test_years = args.start, args.end, args.split, args.test_years 

#     # Features engineering and split 
#     trainset, testset, split_time = prep_data(repo, start, end, test_years, split) 

#     # ERROR IF TRAINSET OR TESTSET ARE EMPTY 
#     # Features first, over the whole history, then restrict: lags keep their real history.
#     # if trainset.empty or testset.empty:
#     #     parser.error(f"split at {args.split.date()} leaves train={len(trainset)} rows, test={len(testset)} rows")

#     # Training -----------------
#     features = [c for c in trainset.columns if c not in [TARGET, TIME, "date"]]
#     params = DEFAULT_PARAMS | dict(args.param)
#     model = XGBRegressor(**params).fit(trainset[features], trainset[TARGET])

#     # store model 
#     if MODEL_OUTPUT: 
#         MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True) 
#         joblib.dump({"model": model, "features": features, "params": params, 
#                      "split_time": args.split}, MODEL_OUTPUT) 

#     # Evaluation ---------------
#     metrics = evaluate(model, testset, features) | {
#         "split_time": split_time.isoformat(), "n_train": len(trainset), "params": params,
#     }
#     print(json.dumps(metrics, indent=2))

#     # store metrics 
#     if METRIC_OUTPUT: 
#         METRIC_OUTPUT.parent.mkdir(parents=True, exist_ok=True) 
#         METRIC_OUTPUT.write_text(json.dumps(metrics, indent=2)) 
#     return 0 




# def param_arg(text: str) -> tuple[str, object]:
#     '''argparse type: "max_depth=6" -> ("max_depth", 6). Values are parsed as JSON numbers when possible.'''
#     key, sep, value = text.partition("=")
#     if not sep or not key:
#         raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got '{text}'")
#     try:
#         return key, json.loads(value)           # "6" -> 6, "0.03" -> 0.03, "true" -> True
#     except json.JSONDecodeError:
#         return key, value                       # anything else stays a string




# def parse_args(argv: list[str] | None = None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
#     parser = argparse.ArgumentParser(description="Train and evaluate the taxi demand model.")
#     parser.add_argument("--start", type=date_arg, help="ignore data before this time (default: all)")
#     parser.add_argument("--end", type=date_arg, help="ignore data after this time (default: all)")
#     parser.add_argument("--split", type=date_arg,
#                         help="test set starts here (default: --test-years before the last date)")
#     parser.add_argument("--test-years", type=int, default=1, help="size of the default test set (default: 1)")
#     parser.add_argument("--param", type=param_arg, action="append", default=[], metavar="KEY=VALUE",
#                         help="override one of DEFAULT_PARAMS; repeat for several")
#     parser.add_argument("--model-out", type=Path, help="save the model, its feature list and params (joblib)")
#     parser.add_argument("--metrics-out", type=Path, help="save the metrics (JSON)")
#     add_db_arg(parser)
#     return parser, parser.parse_args(argv)



# @dataclass
# class TrainArgs:
#     start:datetime
#     end:datetime
#     split: datetime
#     test_years:datetime
#     param:dict
#     model_out:Path = field(default_factory=lambda: list(MODEL_OUTPUT))
#     metrics_out:Path = field(default_factory=lambda: list(METRIC_OUTPUT))
#     db: Path = DEFAULT_DB                                   # from common.cli

#     @classmethod
#     def from_cli(cls, argv: list[str] | None = None) -> "TrainArgs":
#         parser = argparse.ArgumentParser(description="Train and evaluate the taxi demand model.")
#         parser.add_argument("--start", type=date_arg, help="ignore data before this time (default: all)")
#         parser.add_argument("--end", type=date_arg, help="ignore data after this time (default: all)")
#         parser.add_argument("--split", type=date_arg,
#                             help="test set starts here (default: --test-years before the last date)")
#         parser.add_argument("--test-years", type=int, default=1, help="size of the default test set (default: 1)")
#         parser.add_argument("--param", type=param_arg, action="append", default=[], metavar="KEY=VALUE",
#                             help="override one of DEFAULT_PARAMS; repeat for several")
#         parser.add_argument("--model-out", type=Path, help="save the model, its feature list and params (joblib)")
#         parser.add_argument("--metrics-out", type=Path, help="save the metrics (JSON)")
#         add_db_arg(parser)
#         args = parser.parse_args(argv)
#         return cls(
#             start = args.start, 
#             end = args.end, 
#             split = args.split, 
#             test_years = args.test_years, 
#             param = args.param, 
#             model_out = args.model_out, 
#             metrics_out = args.metrics_out
#         )



