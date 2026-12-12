#!/bin/sh
# Daily forecast with the @champion model, logged to MLflow (forecast.csv).
# --horizon 0 --no-fetch-future: up to now, stored weather only (no Open-Meteo call).
set -e
exec python src/forecasting.py --horizon 0 --no-fetch-future
