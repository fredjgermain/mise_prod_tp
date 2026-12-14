# Forecasting hourly NYC green taxi demand

[![CI/CD](https://github.com/fredjgermain/mise_prod_tp/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/fredjgermain/mise_prod_tp/actions/workflows/ci-cd.yml)

An end-to-end MLOps project: forecast the number of NYC green taxi trips per hour, from the trip history, the weather and the holidays.

- **Data pipelines (ETL):** fetch, validate, fill gaps, quarantine invalid rows, report every run.
- **Training** with experiment tracking and a **model registry** (MLflow): a new model becomes `@champion` only if it is better than the current one.
- **Recursive forecasting** with the champion: each predicted hour becomes a lag of the following ones.
- **Monitoring:** drift checks on demand and weather, and the real error of past forecasts once the data is published.
- **Web UI** (Streamlit), read only.
- **Deployment on Azure**, automated with the Azure CLI, and removed with one command.
- **CI/CD** with GitHub Actions: the tests run on every push; a push to `main` that passes them is deployed to Azure.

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
deploy/postgres/         PostgreSQL image for the Azure deployment (creates the "mlflow" database)
Dockerfile               one image for every job and app
deploy.ps1, run.ps1,     Azure: create the deployment, run its jobs,
update.ps1, teardown.ps1        deploy new code, delete everything
pause.ps1, resume.ps1    Azure: stop / restart the deployment without deleting it
setup-cicd.ps1           Azure + GitHub: one-time setup of continuous deployment
.github/workflows/       CI/CD: tests on every push, deployment on a push to main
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

PowerShell scripts, at the root of the repository:

| Script | Does | When |
|---|---|---|
| `deploy.ps1` | creates every resource, in one resource group; starts no job | once |
| `run.ps1` | starts the first load, or one job (`-Job etl`, `train`, `forecast`, `drift`); `-Wait` follows it to the end | after `deploy.ps1`, then whenever needed |
| `update.ps1` | deploys the last tested version of the code (or a given one), keeping the data and the models | after a push to `main` |
| `pause.ps1` / `resume.ps1` | stop the apps and suspend the jobs / restart them and run the first load again | between test sessions |
| `teardown.ps1` | deletes everything | at the end |
| `setup-cicd.ps1` | lets GitHub Actions deploy each push to `main` (see [CI/CD](#cicd)) | once, optional |
 Nothing needs to be installed if you use **Azure Cloud Shell**.

**Images: built by GitHub Actions, not in Azure.** On each push to `main` that passes the tests, the workflow builds the two images (the code, and PostgreSQL) and publishes them to GitHub's container registry: `ghcr.io/fredjgermain/taxi-demand` and `ghcr.io/fredjgermain/taxi-demand-postgres`, tagged with the commit id and `main` (see [CI/CD](#cicd)). The scripts only point Azure to them: nothing is built in Azure, no Docker is needed, and the deployed code is always a version that passed the tests. The images are public, so Azure pulls them without credentials.

**What gets created:**
- a storage account for the MLflow artifacts;
- a Container Apps environment with:
  - PostgreSQL, for the data and the MLflow store (internal only, **not persisted**: see below);
  - the MLflow server (internal only);
  - the web UI (public URL, no login: it only reads data);
  - 4 scheduled jobs: ETL and forecast (daily), drift (daily), training (monthly);
  - a `bootstrap` job for the first load.

**You need** an Azure subscription where you can create resources (e.g. Azure for Students). The images must exist on ghcr.io and be public: they are as long as this repository's workflow has run on `main` and its two packages were made public once (see [CI/CD](#cicd)).

**Data persistence: a choice of convenience for testing.** PostgreSQL runs as a container, and its data lives on that container's disk. If the container restarts (crash, Azure maintenance), the data and the MLflow runs are lost, and the first load must run again (`bootstrap` job, step 2). This is acceptable for a deployment that only lives for the time of the tests. The managed service, Azure Database for PostgreSQL, was the first choice, but Azure for Students repeatedly refused it in its allowed regions (no capacity, or the small sizes not offered). **Ideally the data would be persisted:** a lasting deployment would use Azure Database for PostgreSQL. Only the connection strings would change, not the code.

### 1. Deploy

1. Open **Cloud Shell** in the [Azure portal](https://portal.azure.com) (the `>_` icon), and choose **PowerShell**. `az`, `git` and PowerShell are already installed, and you're already logged in.

   **To use your own Windows machine instead:**
   - Install [PowerShell 7](https://learn.microsoft.com/powershell/scripting/install/installing-powershell) (signed by Microsoft, so Smart App Control allows it):
     ```powershell
     winget install --id Microsoft.PowerShell --source winget
     ```
   - Install the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli), if `az --version` doesn't already work:
     ```powershell
     winget install --id Microsoft.AzureCLI -e
     ```
   - Open a **new** terminal (so it finds the new programs), start PowerShell 7, then log in:
     ```powershell
     pwsh
     ```
     ```powershell
     az login
     ```
   - Run the scripts from PowerShell 7, not Windows PowerShell 5.1: they start with `#Requires -Version 7.3` and refuse 5.1. PowerShell 7 installs alongside 5.1, which stays the default in many terminals. `$PSVersionTable.PSVersion` shows which one you're in.
   - **To make PowerShell 7 the default in VS Code:** `Ctrl+Shift+P` → **Terminal: Select Default Profile** → choose **PowerShell** (the one with `pwsh` in its path, not **Windows PowerShell**), then open a new terminal. Without this, a reopened VS Code is back in 5.1, and `pwsh` must be typed again.

2. Get the code, then run the script:

   ```
   git clone https://github.com/fredjgermain/mise_prod_tp.git
   cd mise_prod_tp
   ./deploy.ps1
   ```

   The script:
   - checks that the images exist and are public (before creating anything);
   - picks a region the subscription allows (see below);
   - creates the resources;
   - generates the database password, which is only stored as an Azure secret;
   - prints the **UI address** and the next command.

   It takes about 20 minutes, most of it Azure creating the Container Apps environment (13 to 15 min, measured 2026-12-13 in Sweden Central).

**Which version gets deployed.** By default `deploy.ps1` and `update.ps1` take the tag `main`: the last commit of `main` that passed the tests. Changes that aren't pushed, or whose workflow run hasn't finished, are **not** included. `-Tag <commit id>` takes the version built from a given commit instead. The images are looked up under `ghcr.io/<owner>`, the owner of the clone's GitHub repository (its `origin` remote); without a clone (only the `.ps1` files downloaded), under `ghcr.io/fredjgermain`. `deploy.ps1 -Images ghcr.io/<owner>` chooses another owner, e.g. for a fork.

**Region.** Some subscriptions, Azure for Students in particular, only allow a few regions. By default the script reads that list and takes the first of `swedencentral`, `francecentral`, `canadacentral`, `eastus2` that is allowed (or the first allowed region otherwise). Without such a policy, it uses `swedencentral`. To list the allowed regions, or to choose one:

```
az policy assignment list --disable-scope-strict-match --query "[].parameters.listOfAllowedLocations.value[]" --output tsv
./deploy.ps1 -Location francecentral
```

A region that the policy doesn't allow is refused right away, before anything is created.

**If the script fails** midway, the resources created so far stay. Run `./teardown.ps1 -Yes -Wait`, fix the cause, then `./deploy.ps1` again.

### 2. Run the first load

```
./run.ps1 -Wait
```

This starts the `bootstrap` job: ETL → training → forecast → drift, in one execution. It took about 2 minutes on an empty database (measured 2026-12-13; the full ETL, every TLC month since 2024, is the longest part). The job allows up to 4 hours, should the sources be slow.

- **`-Wait`** prints the status every 30 seconds until the end. Without it, the script returns right away. Either way, the job runs in Azure: closing the window doesn't stop it.
- **Progress:** `run.ps1` prints a link that opens the run's console log in the portal (Log Analytics, query already run). The lines arrive 2 to 5 minutes late: click **Run** in that page to refresh. Without the link: Portal → resource group → `bootstrap` → Execution history → Console. You'll see `[bootstrap] 1/4 ETL`, one `[FETCHING] ...` line per TLC month, then `2/4 training`, `3/4 forecast`, `4/4 drift`, `done`.
- **Status only:**

  ```
  az containerapp job execution list --resource-group rg-taxi-demand --name bootstrap --output table
  ```

Until it finishes, the UI shows "Could not read the project data". That is expected.

### 3. Open the UI

Open the address printed by `deploy.ps1`. The first visit after a pause takes a few seconds: the UI stops when nobody uses it.

From then on, the scheduled jobs keep it up to date: ETL, forecast and drift every day, training every month.

### 4. Run again, or deploy new code

No need to redeploy:

| To | Run |
|---|---|
| run one job now | `./run.ps1 -Job train` (or `etl`, `forecast`, `drift`), add `-Wait` to follow it |
| run the first load again (e.g. after the `postgres` container restarted and lost its data) | `./run.ps1` |
| deploy a new version of the code | push it to `main`, wait for the workflow's `build` job, then `./update.ps1`: updates the jobs, the UI and MLflow to the new image, in 1 to 2 minutes. With CI/CD set up, the push alone is enough |
| roll back to a previous version | `./update.ps1 -Tag <commit id>`: each commit of `main` that passed the tests has its image (a short id works in a clone) |

- Running a job again is safe: the ETL only adds what is missing, and training registers a new version, which becomes `@champion` only if it is better.
- `run.ps1` refuses to start a job that is already running. `update.ps1` refuses to run while a job is running (`-Force` to override).
- `update.ps1` never touches the `postgres` app, so the data is kept.

### 5. Pause between test sessions (optional)

```
./pause.ps1
./resume.ps1 -Wait
```

`pause.ps1` stops the apps (`ui`, `mlflow`, `postgres`) and suspends the scheduled jobs: while paused, only the storage costs anything (cents per day, against about $1 to $1.50 per day running). **The data is lost**, as on any restart of the `postgres` container (not persisted): `resume.ps1` restarts everything, then runs the first load again (`-NoLoad` to skip it). It asks for confirmation (`-Yes` to skip) and refuses while a job is running. Compared with `teardown.ps1` + `deploy.ps1`, it keeps the resources, the UI address and the CI/CD connection, and restarts in a few minutes instead of about 25.

### 6. Remove everything

```
./teardown.ps1
```

This deletes the resource group with everything in it: data and models. The images stay on GitHub. It **can't be undone**, and it stops all costs.

## CI/CD

The workflow [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) has three jobs:

| Job | When | Does |
|---|---|---|
| `test` | every push and pull request | installs `requirements-dev.txt` on Ubuntu, Python 3.12, and runs the test suite (about 3 minutes, of which 2 for the tests) |
| `build` | a push to `main`, once `test` passes | builds the two images and publishes them to ghcr.io, tagged with the commit id and `main` (a few minutes; faster when `requirements.txt` hasn't changed, thanks to the build cache) |
| `deploy` | after `build` | signs in to Azure and runs `./update.ps1 -Tag <commit id>`: the image of this commit, jobs and apps updated, data and models kept (1 to 2 minutes) |

**Once, after the first `build`: make the two images public.** GitHub publishes new images as private, and Azure pulls them without credentials. On GitHub: your profile → **Packages** → `taxi-demand` → **Package settings** → **Danger Zone** → **Change visibility** → **Public**; same for `taxi-demand-postgres`. This **can't be undone**, which is fine here: the images only contain this public repository's code (no secret; the passwords are Azure secrets, set at deployment). Until then, `deploy.ps1` and `update.ps1` stop with a message saying so, before changing anything. The images are published with the workflow's own token: no secret to set.

**Continuous deployment needs a one-time setup** by the owner of the Azure subscription, after `az login`:

```
./setup-cicd.ps1
```

It creates a managed identity in its own resource group (`rg-taxi-cicd`, free, kept by `teardown.ps1`) and lets this repository's `main` branch sign in as it. The sign-in uses OIDC: no password or secret is stored in GitHub, only three identifiers set as repository variables. The identity gets the Contributor role on the deployment's resource group only (`deploy.ps1` grants it again after a teardown and redeployment). `deploy` is skipped while the variables don't exist, and it ends with a notice, not an error, when there is no deployment.

**Without the setup, or on another subscription** (e.g. the teacher's): the tests still run on every push, and deploying a new version is one manual command after the push and its `build` job, `./update.ps1` (1 to 2 minutes). In an ideal setting, every subscription that hosts the deployment would be connected to the repository and nothing would be manual; here the connection belongs to the subscription that runs `setup-cicd.ps1`.

**Limits:**
- `deploy` refuses to run while an Azure job is running (the workflow run fails; run it again from the Actions tab).
- It never updates the `postgres` app, so the data isn't lost; schema changes in the database aren't handled (none so far).

## License and data

School project (cégep, AI program, "mise en production"). The TLC and Open-Meteo data belong to their providers; Open-Meteo's free tier is for non-commercial use.
