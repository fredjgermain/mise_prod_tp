#!/bin/sh
# First load of a new deployment, in one job execution: data, the two models (first champion),
# first forecast, first drift report.
# Each step must succeed before the next one starts (set -e). The full ETL is the long part.
set -e
echo "[bootstrap] 1/5 ETL (full period: every TLC month since 2024, weather archive, holidays)"
python src/etl_orchestration.py
echo "[bootstrap] 2/5 training: full model (lags + calendar + weather + holidays)"
python src/training.py
echo "[bootstrap] 3/5 training: calendar model (lags + calendar, reduced baseline)"
python src/training.py --feature-set calendar
echo "[bootstrap] 4/5 forecast"
python src/forecasting.py --horizon 0 --no-fetch-future
echo "[bootstrap] 5/5 drift"
python src/drift.py
echo "[bootstrap] done"
