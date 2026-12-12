#!/bin/sh
# Streamlit UI. --server.address 0.0.0.0 overrides "localhost" from .streamlit/config.toml,
# otherwise nothing outside the container can reach it.
set -e
exec streamlit run src/ui/app.py --server.address 0.0.0.0 --server.port 8501
