FROM python:3.12-slim

# GIT_PYTHON_REFRESH=quiet: MLflow looks for git to tag runs with the code version; there is none in the image
ENV TZ=America/New_York \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    GIT_PYTHON_REFRESH=quiet

# tzdata: local time = New York (taxi times); libgomp1: needed by xgboost
RUN apt-get update \
 && apt-get install -y --no-install-recommends tzdata libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY .streamlit/ .streamlit/
COPY deploy/ deploy/
RUN sed -i 's/\r$//' deploy/*.sh            # CRLF -> LF (files edited on Windows)

# each job or app gives its own command: sh deploy/<role>.sh
CMD ["sh", "deploy/forecast.sh"]
