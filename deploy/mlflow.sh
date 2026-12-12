#!/bin/sh
# MLflow tracking server: runs and registry in PostgreSQL, artifacts in Blob Storage (proxied by the server).
set -e
# --workers 2: the default (4) can exceed the 1 GiB of the container
exec mlflow server --host 0.0.0.0 --port 5000 --workers 2 \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --artifacts-destination "$MLFLOW_ARTIFACTS_DESTINATION" \
  --allowed-hosts "$MLFLOW_SERVER_ALLOWED_HOSTS"
