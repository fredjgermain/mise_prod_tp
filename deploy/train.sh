#!/bin/sh
# Monthly training: register the new version, promote it to @champion if it is better.
set -e
exec python src/training.py
