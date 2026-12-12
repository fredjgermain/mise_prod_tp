#!/bin/sh
# First load of a new deployment, in one job execution: data, first champion, first forecast, first drift report.
# Each step must succeed before the next one starts (set -e). The full ETL is the long part.
set -e
echo "[bootstrap] 1/4 ETL (full period: every TLC month since 2024, weather archive, holidays)"
python src/etl_orchestration.py
echo "[bootstrap] 2/4 training"
python src/training.py
echo "[bootstrap] 3/4 forecast"
python src/forecasting.py --horizon 0 --no-fetch-future
echo "[bootstrap] 4/4 drift"
python src/drift.py
echo "[bootstrap] done"
