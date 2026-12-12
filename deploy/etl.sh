#!/bin/sh
# Daily ETL: taxi, weather and holidays into the database (DATABASE_URL), report in MLflow.
set -e
exec python src/etl_orchestration.py
