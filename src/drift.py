# python src/drift.py
# python src/drift.py --forecast-run <mlflow run id of a forecast>

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                               # no display in a job / container
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import tyro
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common.ports import IRepository
from infra.factory import make_repository 
from common.ingestor import Ingestor
from common.tracking import setup_mlflow
from domain.sources import TAXI_SOURCE, WEATHER_SOURCE
from init_db import DEFAULT_DB

DRIFT_EXPERIMENT = "taxi-drift"
WEATHER_NUM = ["tmax", "tmin", "prcp", "wind"]      # snow and the flags: too rare for a 4-week test
TARGET_TEST = ("wasserstein", 0.2)                  # hourly demand: normed distance, drift if >= 0.2
WEATHER_TEST = ("ks", 0.05)                         # daily weather: K-S p-value, drift if < 0.05
DRIFT_SHARE = 0.5                                   # dataset drift if >= half of the columns drift


def column_score(ref: np.ndarray, cur: np.ndarray, method: str) -> float:
    '''K-S: p-value (small = different). Wasserstein: distance / std of the reference (unitless).'''
    if method == "ks":
        return float(stats.ks_2samp(ref, cur).pvalue)
    if method == "wasserstein":
        std = float(np.std(ref))
        return float(stats.wasserstein_distance(ref, cur) / std) if std else 0.0
    raise ValueError(f"unknown method {method}")


def is_drift(score: float, method: str, threshold: float) -> bool:
    return score < threshold if method == "ks" else score >= threshold


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], method: str, threshold: float) -> dict:
    '''Per-column scores, drifted columns, share of drifted columns, dataset verdict.'''
    scores = {c: column_score(reference[c].dropna().to_numpy(float), current[c].dropna().to_numpy(float), method)
              for c in columns}
    drifted = sorted(c for c, s in scores.items() if is_drift(s, method, threshold))
    share = len(drifted) / len(columns)
    return {"method": method, "threshold": threshold, "scores": scores, "drifted": drifted,
            "share": share, "detected": share >= DRIFT_SHARE,
            "n_reference": len(reference), "n_current": len(current)}


def drift_figure(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], summary: dict):
    '''One histogram per column, reference vs current, on shared bins.'''
    fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 3), squeeze=False)
    for ax, c in zip(axes[0], columns):
        ref, cur = reference[c].dropna(), current[c].dropna()
        bins = np.histogram_bin_edges(pd.concat([ref, cur]), bins=30)
        ax.hist(ref, bins=bins, density=True, alpha=0.5, label="reference")
        ax.hist(cur, bins=bins, density=True, alpha=0.5, label="current")
        ax.set_title(f"{c}: {summary['scores'][c]:.3g}" + (" DRIFT" if c in summary["drifted"] else ""))
    axes[0][0].legend()
    fig.tight_layout()
    return fig


def window(df: pd.DataFrame, time_col: str, end: pd.Timestamp, days: int) -> pd.DataFrame:
    return df[(df[time_col] > end - pd.Timedelta(days=days)) & (df[time_col] <= end)]


def same_months_before(df: pd.DataFrame, time_col: str, current: pd.DataFrame, gap_days: int = 60) -> pd.DataFrame:
    '''Reference: every earlier row in the same calendar months as `current` (all previous years).'''
    earlier = df[time_col] < current[time_col].min() - pd.Timedelta(days=gap_days)
    return df[earlier & df[time_col].dt.month.isin(set(current[time_col].dt.month))]


def performance(scored: pd.DataFrame) -> dict:
    '''Realized error of a past forecast (Y = realized, Y_pred = forecast).'''
    y, p = scored["Y"].to_numpy(float), scored["Y_pred"].to_numpy(float)
    nonzero = y > 0
    return {"mae": mean_absolute_error(y, p),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mape": float(np.mean(np.abs(y[nonzero] - p[nonzero]) / y[nonzero])) if nonzero.any() else float("nan"),
            "r2": r2_score(y, p) if len(y) > 1 else float("nan"),
            "bias": float(np.mean(p - y))}                  # > 0: the model over-forecasts


@dataclass
class DriftCliDto:
    window_days: int = 28                   # current window of realized data
    forecast_run: str | None = None         # MLflow run id of a forecast: performance on its realized hours
    db: Path = DEFAULT_DB


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(DriftCliDto, args=argv)

    repo:IRepository = make_repository(args.db) 
    dft, taxi_interval = Ingestor(repo, TAXI_SOURCE).ingest_curated()
    dfw, _ = Ingestor(repo, WEATHER_SOURCE).ingest_curated()
    t, d = TAXI_SOURCE.time_field, WEATHER_SOURCE.time_field
    last = pd.Timestamp(taxi_interval.upper)

    # (reference, current, columns, test)
    cur_w = window(dfw, d, pd.Timestamp(dfw[d].max()), args.window_days)
    checks = {
        # 1. target: realized hourly demand vs the same weeks one year earlier
        "target": (window(dft, t, last - pd.DateOffset(years=1), args.window_days),
                   window(dft, t, last, args.window_days), ["Y"], TARGET_TEST),
        # 2. weather (one row per day) vs the same months of every previous year
        "weather": (same_months_before(dfw, d, cur_w), cur_w, WEATHER_NUM, WEATHER_TEST),
    }

    setup_mlflow(DRIFT_EXPERIMENT)
    with mlflow.start_run(run_name=f"drift_{pd.Timestamp.now():%Y%m%d_%H%M}"):
        mlflow.log_params({"window_days": args.window_days, "last_realized": last.isoformat()})
        for name, (reference, current, columns, (method, threshold)) in checks.items():
            summary = drift_report(reference, current, columns, method, threshold)
            fig = drift_figure(reference, current, columns, summary)
            mlflow.log_figure(fig, f"reports/drift_{name}.png")
            plt.close(fig)
            mlflow.log_dict(summary, f"reports/drift_{name}.json")
            mlflow.log_metrics({f"{name}_drift_share": summary["share"], f"{name}_drift_detected": float(summary["detected"])}
                               | {f"{name}_score_{c}": s for c, s in summary["scores"].items()})
            print(f"{name:<8} {'DRIFT' if summary['detected'] else 'ok':<5} share {summary['share']:.2f} | "
                  f"{method} {', '.join(f'{c} {s:.3g}' for c, s in summary['scores'].items())} | drifted {summary['drifted']}")

        # 3. performance of a past forecast, on the hours that are now realized
        if args.forecast_run:
            path = mlflow.artifacts.download_artifacts(run_id=args.forecast_run, artifact_path="forecast.csv")
            scored = pd.read_csv(path, parse_dates=[t]).merge(dft[[t, "Y"]], on=t)
            if scored.empty:
                print(f"forecast {args.forecast_run[:8]}: no realized hours yet")
            else:
                perf = performance(scored)
                mlflow.log_metrics({f"realized_{k}": v for k, v in perf.items()} | {"realized_hours": len(scored)})
                mlflow.MlflowClient().log_metric(args.forecast_run, "realized_mae", perf["mae"])   # also on the forecast run
                print(f"forecast {args.forecast_run[:8]}: {len(scored)} realized hours | "
                      + " ".join(f"{k} {v:.3g}" for k, v in perf.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())