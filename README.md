# Forecasting hourly NYC green taxi demand

An end-to-end MLOps project: forecast the number of NYC green taxi trips per hour, from the trip history, the weather and the holidays.

- **Data pipelines (ETL):** fetch, validate, fill gaps, quarantine invalid rows, report every run.
- **Training** with experiment tracking and a **model registry** (MLflow): a new model becomes `@champion` only if it is better than the current one.
- **Recursive forecasting** with the champion: each predicted hour becomes a lag of the following ones.
- **Monitoring:** drift checks on demand and weather, and the real error of past forecasts once the data is published.
- **Web UI** (Streamlit), read only.
- **Deployment on Azure**, automated with the Azure CLI, and removed with one command.

```
NYC TLC (trips, monthly) ─┐
Open-Meteo (weather) ─────┼─▶ ETL ─▶ database ─┬─▶ training ─▶ MLflow registry (@champion) ─┐
holidays (package) ───────┘                    ├────────────────────────────────────────────┴─▶ forecasting ─┐
                                               ├─▶ drift / real error ◀───────────────────────────────────────┤
                                               └──────────────────────────────▶ web UI (read only) ◀──────────┘
```

## Data and model

| Source | Content | Notes |
|---|---|---|
| [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | green taxi trips, aggregated per hour | published monthly, about **2 months late** |
| [Open-Meteo](https://open-meteo.com/) | daily temperature, precipitation, snow, wind, fog/thunder flags | archive + forecast, free tier with a request quota |
| [`holidays`](https://pypi.org/project/holidays/) | US federal holidays + New Year's Eve | computed locally |

- **Model:** XGBoost on 18 lag features (previous hours, same hour 1 to 7 days before, 7- and 14-day rolling statistics, EWM), plus calendar, weather and holiday features.
- **Promotion:** a new version must reach r2 ≥ 0.85, and beat the current champion on the same test set. Otherwise it is registered as `@challenger` (or rejected).
- **Times** are New York local time.

## Repository layout

```
src/
├── common/              ports (repository interface), ingestor, MLflow helpers, utilities: imports no other layer
├── domain/              the 3 sources: schemas, fetchers, transformers, features
├── etl/                 generic ETL pipeline: validation, quarantine, reports
├── infra/               repositories: SQLite (local) and PostgreSQL (Azure), chosen by factory.py
├── ui/                  Streamlit app (app.py) and its read-only data layer (data.py)
├── etl_orchestration.py runs the ETL of every source
├── training.py          trains, logs to MLflow, registers and promotes
├── forecasting.py       recursive forecast with the champion
└── drift.py             drift checks, real error of a past forecast
test/                    unit and end-to-end tests (offline, temporary databases)
deploy/                  start script of each container (ETL, forecast, drift, training, UI, MLflow, first load)
Dockerfile               one image for every job and app
.streamlit/config.toml   UI theme and server settings
```

## Run locally

Requires [conda](https://docs.conda.io/) (Miniconda is enough). From the repository root:

```
conda env create -f environment.yml
conda activate mise_prod_tp
```

**1. Produce the data, the model and a forecast.** The first ETL downloads every TLC month since 2024 and the weather archive, so it takes a while. The next runs only add what is new.

```
python src/etl_orchestration.py
python src/training.py
python src/forecasting.py --horizon 0 --no-fetch-future
python src/drift.py
```

- Data goes to `data/local.db` (SQLite). Runs, models and artifacts go to `data/mlflow.db` and `data/mlartifacts/`.
- `--horizon 0 --no-fetch-future` forecasts up to now with the stored weather only: no extra Open-Meteo call.
- `drift.py` is optional. It fills the Monitoring tab.

**2. Open the UI:**

```
streamlit run src/ui/app.py
```

It opens http://localhost:8501. After a new ETL, training or forecast run, click **Refresh data** in the sidebar.

| Tab | Content |
|---|---|
| Home | status tiles (last data per source, champion, last forecast), pipeline |
| Data | sources, taxi series, hour × weekday heatmap, monthly totals, weather, holidays, ETL history, quarantine |
| Models | registered versions (champion first), metrics, top features, test figure |
| Forecast | recent demand + forecast, horizon slider, uncertainty band, CSV download |
| Monitoring | drift verdicts and scores, real error of past forecasts |

**3. Optional, the MLflow UI**, in a second terminal:

```
mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000
```

**Tests** (offline, about 4 minutes):

```
python -m pytest
```

## Deploy on Azure

<!-- TODO (author): deploy.ps1 and teardown.ps1 are not written yet. Check the parameter names and the expected duration below once they exist and have been run once. -->

One script creates everything in a single resource group, and another deletes it. Nothing needs to be installed if you use **Azure Cloud Shell**.

**What gets created:**
- a container registry, holding one image built from this repository;
- PostgreSQL, for the data and the MLflow store, plus a storage account for the MLflow artifacts;
- a Container Apps environment with:
  - the MLflow server (internal only);
  - the web UI (public URL, no login: it only reads data);
  - 4 scheduled jobs: ETL and forecast (daily), drift (daily), training (monthly);
  - a `bootstrap` job for the first load.

**You need** an Azure subscription where you can create resources (e.g. Azure for Students).

### 1. Deploy

1. Open **Cloud Shell** in the [Azure portal](https://portal.azure.com) (the `>_` icon), and choose **PowerShell**. `az`, `git` and PowerShell are already installed, and you're already logged in.

   To use your own machine instead: install the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) and [PowerShell 7](https://learn.microsoft.com/powershell/scripting/install/installing-powershell), then run `az login`.

2. Get the code, then run the script:

   ```
   git clone https://github.com/fredjgermain/mise_prod_tp.git
   cd mise_prod_tp
   ./deploy.ps1
   ```

   The script:
   - builds the image in Azure (no Docker needed);
   - creates the resources, in `canadacentral` by default (`./deploy.ps1 -Location eastus` for another region);
   - generates the database password, which is only stored as an Azure secret;
   - starts the first load;
   - prints the **UI address**.

   It takes about 15 to 20 minutes, most of it creating PostgreSQL.

### 2. Wait for the first load

The `bootstrap` job runs ETL → training → forecast → drift, in one execution. The full ETL is the long part (about 3 years of monthly TLC files); the job allows up to 4 hours.

- **Progress:** Portal → resource group → `bootstrap` → Execution history → Console logs. You'll see `[bootstrap] 1/4 ETL`, one `[FETCHING] ...` line per TLC month, then `2/4 training`, `3/4 forecast`, `4/4 drift`, `done`.
- **Status only:**

  ```
  az containerapp job execution list --resource-group rg-taxi-demand --name bootstrap --output table
  ```

Until it finishes, the UI shows "Could not read the project data". That is expected.

### 3. Open the UI

Open the address printed by `deploy.ps1`. The first visit after a pause takes a few seconds: the UI stops when nobody uses it.

From then on, the scheduled jobs keep it up to date: ETL, forecast and drift every day, training every month.

### 4. Remove everything

```
./teardown.ps1
```

This deletes the resource group with everything in it: data, models, images. It **can't be undone**, and it stops all costs.

## License and data

School project (cégep, AI program, "mise en production"). The TLC and Open-Meteo data belong to their providers; Open-Meteo's free tier is for non-commercial use.
