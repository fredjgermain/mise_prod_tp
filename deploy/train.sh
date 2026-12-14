#!/bin/sh
# Monthly training of the two models, compared in the registry (same test period):
#   full      lags + calendar + weather + holidays: the main model, promoted to @champion if better
#   calendar  lags + calendar only: reduced baseline (what weather and holidays add), normally @challenger
set -e
python src/training.py
exec python src/training.py --feature-set calendar
