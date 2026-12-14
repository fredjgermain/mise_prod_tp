# python src/training.py
# python src/training.py --feature-set calendar          # reduced model: lags + calendar (no weather, no holidays)
# python src/training.py --split 2025-10-01 --no-promote
# python src/training.py --no-early-stopping --param.n-estimators 300 --param.max-depth 5

import sys
import json
import time
import joblib
import matplotlib
matplotlib.use("Agg")                                   # figures without a screen
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from sklearn.metrics import r2_score
import tyro

from xgboost import XGBRegressor

from infra.factory import describe_db, make_repository 
from common.ports import IRepository
from common.ingestor import Ingestor
from common.tracking import MODEL_NAME, TRAINING_EXPERIMENT, alias_version, numeric, setup_mlflow
from domain.sources import TAXI_SOURCE, WEATHER_SOURCE, HOLIDAY_SOURCE
from domain.feature_engineering import features_engineering, calendar_columns, LAG_COLS, HISTORY_HOURS, TARGET, TIME_FIELD
from common.model_func import split_dataset, eval
from init_db import DEFAULT_DB


# Overfitting fix (2026-12-13): depth 8 / min_child_weight 7 / 700 trees fitted the training period too closely
# (test MAE / train MAE = 2.06). Shallower trees + early stopping: same test r2, ratio about 1.1 to 1.3.
DEFAULT_PARAMS = {
    "max_depth": 6,
    "learning_rate": 0.03,
    "n_estimators": 300,            # used as is only with --no-early-stopping, or when the training set is too short
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 20,
}

MODEL_OUTPUT = Path(__file__).parent.parent / "artifacts" / "model.joblib"
METRIC_OUTPUT = Path(__file__).parent.parent / "artifacts" / "metrics.json"
MIN_R2 = 0.85               # quality gate: below it, the version is registered but never promoted

# Two models, compared in the same registry (champion / challenger):
#   full:     lags + calendar + weather + holidays (the main model)
#   calendar: lags + calendar only, a reduced baseline: shows what weather and holidays add
FeatureSet = Literal["full", "calendar"]


def select_features(features: list[str], feature_set: FeatureSet) -> list[str]:
    '''The features of a feature set, in the training order (lags first, then exogenous).'''
    if feature_set == "full":
        return list(features)
    keep = set(LAG_COLS) | set(calendar_columns())
    return [f for f in features if f in keep]


@dataclass
class TrainCliDto:
    split: datetime | None = None
    param: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    db: Path = DEFAULT_DB
    model_out: Path = MODEL_OUTPUT
    metrics_out: Path = METRIC_OUTPUT
    run_name: str | None = None         # default: xgb_<split>, or xgb_calendar_<split>
    promote: bool = True                # compare with @champion and promote if better
    feature_set: FeatureSet = "full"    # full, or calendar (reduced model: no weather, no holidays)
    early_stopping: bool = True         # choose the number of trees on the last val_days of the training set
    val_days: int = 60                  # validation slice: end of the training set, never the test set
    patience: int = 50                  # stop after this many trees without improvement on the validation slice
    max_trees: int = 2000               # upper bound while searching


# MLflow helpers ---------------------------------------------------------------
def test_figure(testset: pd.DataFrame, model, features: list[str]):
    '''Realized vs predicted (one step) over the last 2 weeks of the test set.'''
    tail = testset.tail(24 * 14)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(tail[TIME_FIELD], tail[TARGET], label="realized", linewidth=1)
    ax.plot(tail[TIME_FIELD], model.predict(tail[features]), label="predicted (1 step)", linewidth=1)
    ax.set_title("Test set: last 2 weeks")
    ax.legend()
    fig.tight_layout()
    return fig


def overfit_metrics(train: dict, test: dict, curve: dict) -> dict:
    '''Overfitting check: the model on the data it learned from (train_*) vs the test set, and the learning curve.
    r2_gap = train r2 - test r2; mae_ratio = test MAE / train MAE (near 1: generalizes; 2 or more: overfits).
    best_n_trees: number of trees where the test RMSE is lowest (the curve logs it, nothing is chosen with it).'''
    test_rmse = curve["test"]
    best = min(range(len(test_rmse)), key=test_rmse.__getitem__) if test_rmse else None
    out = {f"train_{m}": train[m] for m in ("r2", "mae", "rmse", "mae_pct")}
    out |= {"r2_gap": train["r2"] - test["r2"],
            "mae_ratio": test["mae"] / train["mae"] if train["mae"] else float("nan")}
    if best is not None:
        out |= {"best_n_trees": best + 1, "best_test_rmse": float(test_rmse[best]),
                "final_test_rmse": float(test_rmse[-1])}
    return out


def learning_curve_figure(curve: dict, best_n_trees: int | None):
    '''RMSE after each tree, on the training set and on the test set.'''
    fig, ax = plt.subplots(figsize=(10, 3.5))
    trees = range(1, len(curve["train"]) + 1)
    ax.plot(trees, curve["train"], label="train", linewidth=1)
    ax.plot(trees, curve["test"], label="test", linewidth=1)
    if best_n_trees:
        ax.axvline(best_n_trees, color="grey", linestyle="--", linewidth=1, label=f"lowest test RMSE ({best_n_trees} trees)")
    ax.set_xlabel("number of trees")
    ax.set_ylabel("RMSE (trips per hour)")
    ax.set_title("Learning curve: a test curve rising again while train keeps falling means overfitting")
    ax.legend()
    fig.tight_layout()
    return fig


def choose_n_trees(trainset: pd.DataFrame, features: list[str], params: dict, val_days: int,
                   patience: int, max_trees: int) -> dict | None:
    '''Early stopping on the last val_days of the training set (the test set is never used).
    Returns {n_trees, val_start, val_rmse, val_r2}, or None when the training set is too short to hold out
    val_days (less than 3 times the validation length).'''
    val_start = trainset[TIME_FIELD].max().normalize() - pd.Timedelta(days=val_days - 1)
    fit, val = trainset[trainset[TIME_FIELD] < val_start], trainset[trainset[TIME_FIELD] >= val_start]
    if len(fit) < 3 * len(val):
        return None
    m = XGBRegressor(**(params | {"n_estimators": max_trees, "early_stopping_rounds": patience}))
    m.fit(fit[features], fit[TARGET], eval_set=[(val[features], val[TARGET])], verbose=False)
    pred = m.predict(val[features])
    return {"n_trees": int(m.best_iteration) + 1, "val_start": val_start,
            "val_rmse": float(np.sqrt(np.mean((val[TARGET].to_numpy() - pred) ** 2))),
            "val_r2": float(r2_score(val[TARGET], pred))}


def promote(version: str, r2: float, testset: pd.DataFrame) -> str:
    '''Quality gate, then @champion if better than the current champion on the same test set, else @challenger.'''
    client = MlflowClient()
    if r2 < MIN_R2:
        client.set_model_version_tag(MODEL_NAME, version, "validation", "rejected")
        return f"v{version} rejected (r2 {r2:.3f} < {MIN_R2})"

    champion = alias_version("champion")
    if champion is not None:
        uri = f"models:/{MODEL_NAME}@champion"
        champ_features = mlflow.models.get_model_info(uri).signature.inputs.input_names()
        champ_r2 = float(r2_score(testset[TARGET], mlflow.xgboost.load_model(uri).predict(testset[champ_features])))
        mlflow.log_metric("champion_r2", champ_r2)
        if r2 <= champ_r2:
            client.set_registered_model_alias(MODEL_NAME, "challenger", version)
            client.set_model_version_tag(MODEL_NAME, version, "validation", "challenger")
            return f"v{version} @challenger (r2 {r2:.3f} <= champion v{champion} {champ_r2:.3f})"

    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    client.set_model_version_tag(MODEL_NAME, version, "validation", "approved")
    return f"v{version} @champion (r2 {r2:.3f}" + (f" > v{champion})" if champion else ", first champion)")


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(TrainCliDto, args=argv)
    setup_mlflow(TRAINING_EXPERIMENT)

    # Ingestion -------------------------------------------
    repo:IRepository = make_repository(args.db) 
    dft, train_interval = Ingestor(repo, TAXI_SOURCE).ingest_curated()
    dfw, _ = Ingestor(repo, WEATHER_SOURCE).ingest_curated()
    dfh, _ = Ingestor(repo, HOLIDAY_SOURCE).ingest_curated()

    dffeat, features = features_engineering(train_interval, dft, dfw, dfh)
    features = select_features(features, args.feature_set)
    trainset, testset, split = split_dataset(dffeat, TIME_FIELD, args.split)

    # local copies: one per feature set, so training both doesn't overwrite the main model's
    if args.feature_set != "full":
        if args.model_out == MODEL_OUTPUT:
            args.model_out = MODEL_OUTPUT.with_name(f"model_{args.feature_set}.joblib")
        if args.metrics_out == METRIC_OUTPUT:
            args.metrics_out = METRIC_OUTPUT.with_name(f"metrics_{args.feature_set}.json")

    # number of trees: early stopping on the end of the training set, then the model is refit on the whole of it
    params = dict(args.param)
    stopped = (choose_n_trees(trainset, features, params, args.val_days, args.patience, args.max_trees)
               if args.early_stopping else None)
    if stopped:
        params["n_estimators"] = stopped["n_trees"]
    early_stopping = "off" if not args.early_stopping else "on" if stopped else "skipped (training set too short)"
    print(f"early stopping: {early_stopping}, {params['n_estimators']} trees")

    prefix = "xgb" if args.feature_set == "full" else f"xgb_{args.feature_set}"
    with mlflow.start_run(run_name=args.run_name or f"{prefix}_{split:%Y%m%d}") as run:
        mlflow.set_tags({"stage": "training", "strategy": "recursive", "model_family": "xgboost",
                         "feature_set": args.feature_set})
        mlflow.log_params(params | {
            "early_stopping": early_stopping,
            **({"val_start": stopped["val_start"].isoformat(), "patience": args.patience, "max_trees": args.max_trees}
               if stopped else {}),
            "feature_set": args.feature_set,
            "split": split.isoformat(),
            "train_start": trainset[TIME_FIELD].min().isoformat(),
            "test_end": testset[TIME_FIELD].max().isoformat(),
            "n_features": len(features), "n_lag_features": len(LAG_COLS), "history_hours": HISTORY_HOURS,
        })

        # datasets: schema + digest (a fingerprint of the data, not a copy).
        # No source= : MLflow only resolves file paths and a few URI schemes, not postgresql:// (issue 12).
        mlflow.log_param("data_source", describe_db(args.db))
        mlflow.log_input(mlflow.data.from_pandas(trainset, name="train", targets=TARGET), context="training")
        mlflow.log_input(mlflow.data.from_pandas(testset, name="test", targets=TARGET), context="evaluation")

        # Training --------------------------------------------
        t0 = time.perf_counter()
        # eval_set only records the error after each tree (learning curve): nothing is chosen with the test set
        model = XGBRegressor(**params).fit(
            trainset[features], trainset[TARGET], verbose=False,
            eval_set=[(trainset[features], trainset[TARGET]), (testset[features], testset[TARGET])])
        train_s = time.perf_counter() - t0
        history = model.evals_result()
        metric_name = next(iter(history["validation_0"]))                 # rmse for reg:squarederror
        curve = {"metric": metric_name, "train": [float(v) for v in history["validation_0"][metric_name]],
                 "test": [float(v) for v in history["validation_1"][metric_name]]}

        # Evaluation ------------------------------------------
        metrics = eval(model, testset, features, time_field=TIME_FIELD, target=TARGET)
        train_metrics = eval(model, trainset, features, time_field=TIME_FIELD, target=TARGET)
        metrics |= overfit_metrics(train_metrics, metrics, curve) | {
            "split_time": split.isoformat(), "n_train": len(trainset), "params": params,
        }
        mlflow.log_metrics(numeric(metrics) | {"train_duration_s": train_s}
                           | ({"val_rmse": stopped["val_rmse"], "val_r2": stopped["val_r2"]} if stopped else {}))
        mlflow.log_dict(metrics, "metrics.json")
        mlflow.log_dict({"features": features}, "features.json")
        mlflow.log_table(pd.DataFrame({"feature": features, "importance": model.feature_importances_})
                         .sort_values("importance", ascending=False), "feature_importance.json")
        mlflow.log_figure(test_figure(testset, model, features), "figures/test_last_2_weeks.png")
        mlflow.log_figure(learning_curve_figure(curve, metrics.get("best_n_trees")), "figures/learning_curve.png")
        mlflow.log_dict(curve, "learning_curve.json")
        plt.close("all")

        # model: logged + registered; the signature keeps the feature order (lags first, then exog)
        X_example = testset[features].head(5)
        info = mlflow.xgboost.log_model(
            model, name="model",
            signature=infer_signature(X_example, model.predict(X_example)),
            input_example=X_example,
            registered_model_name=MODEL_NAME,
            metadata={"direct": False, "lag_cols": LAG_COLS, "history_hours": HISTORY_HOURS,
                      "split_time": split.isoformat(), "feature_set": args.feature_set},
        )
        version = str(info.registered_model_version)
        MlflowClient().set_model_version_tag(MODEL_NAME, version, "feature_set", args.feature_set)
        decision = promote(version, metrics["r2"], testset) if args.promote else f"v{version} registered"
        mlflow.set_tag("registry", decision)

    # local copy, kept during the transition
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "params": params, "feature_set": args.feature_set,
                 "split_time": split.isoformat(), "mlflow_run_id": run.info.run_id}, args.model_out)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2))

    print(json.dumps(numeric(metrics), indent=2))
    print(f"run {run.info.run_id} | {decision}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
