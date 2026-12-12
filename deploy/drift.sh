#!/bin/sh
# Daily drift checks (target and weather), logged to MLflow.
set -e
exec python src/drift.py
