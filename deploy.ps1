#Requires -Version 7.3
<#
.SYNOPSIS
    Deploys the taxi demand project to Azure in one resource group, then starts the first load.

.DESCRIPTION
    Creates a container registry (image built in Azure, no Docker needed), PostgreSQL (data + MLflow store),
    a storage account (MLflow artifacts), a Container Apps environment with the MLflow server (internal),
    the web UI (public), 4 scheduled jobs and the bootstrap job (first load), then starts the bootstrap.

    Run it from Azure Cloud Shell (PowerShell), or from a machine with the Azure CLI after `az login`.
    Meant for a new deployment: if the resource group already exists, run ./teardown.ps1 first.

.EXAMPLE
    ./deploy.ps1
    ./deploy.ps1 -Location eastus2
#>
param(
    [string]$Location = "canadacentral",
    [string]$ResourceGroup = "rg-taxi-demand"
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true      # a failing az command stops the script
Push-Location $PSScriptRoot                           # the image is built from the repository root
$started = Get-Date

function Step([string]$text) { Write-Host "`n=== $text ($([int]((Get-Date) - $started).TotalMinutes) min)" -ForegroundColor Cyan }
function New-RandomString([int]$length) { -join ((97..122) + (48..57) | Get-Random -Count $length | ForEach-Object { [char]$_ }) }

try {
    # 0. CHECKS ---------------------------------------------------------------------------------------
    Step "Checking the Azure CLI and the subscription"
    $subscription = az account show --query name --output tsv
    Write-Host "Subscription: $subscription"
    if ((az group exists --name $ResourceGroup) -eq "true") {
        throw "Resource group '$ResourceGroup' already exists. Run ./teardown.ps1 first, or use -ResourceGroup <other name>."
    }
    az extension add --name containerapp --upgrade --only-show-errors
    foreach ($ns in "Microsoft.App", "Microsoft.OperationalInsights", "Microsoft.ContainerRegistry",
                    "Microsoft.DBforPostgreSQL", "Microsoft.Storage") {
        az provider register --namespace $ns --wait --only-show-errors
    }

    # NAMES: registry, storage and PostgreSQL names must be unique in all of Azure ------------------
    $suffix = New-RandomString 8
    $Acr = "acrtaxi$suffix"
    $Pg  = "pg-taxi-$suffix"
    $Sa  = "sttaxi$suffix"
    $Cae = "cae-taxi"
    $Tag = "v$(Get-Date -Format yyyyMMddHHmm)"
    $Img = "$Acr.azurecr.io/taxi:$Tag"
    $PgUser = "taxiadmin"
    $PgPassword = "Tx" + (New-RandomString 22) + "9Z"   # letters and digits only (safe in a URL), stored only as Azure secrets

    # 1. RESOURCE GROUP, REGISTRY, IMAGE --------------------------------------------------------------
    Step "Resource group $ResourceGroup in $Location"
    az group create --name $ResourceGroup --location $Location --tags project=taxi-demand --output none

    Step "Container registry $Acr and image build (in Azure)"
    az acr create --resource-group $ResourceGroup --name $Acr --sku Basic --admin-enabled true --output none
    az acr build --registry $Acr --image "taxi:$Tag" .
    $AcrUser = az acr credential show --name $Acr --query username --output tsv
    $AcrPass = az acr credential show --name $Acr --query "passwords[0].value" --output tsv
    $Registry = @("--registry-server", "$Acr.azurecr.io", "--registry-username", $AcrUser, "--registry-password", $AcrPass)

    # 2. POSTGRESQL -----------------------------------------------------------------------------------
    Step "PostgreSQL $Pg (the longest step)"
    az postgres flexible-server create --resource-group $ResourceGroup --name $Pg --location $Location `
        --tier Burstable --sku-name Standard_B1ms --storage-size 32 --version 16 `
        --admin-user $PgUser --admin-password $PgPassword --public-access 0.0.0.0 --yes --output none
    az postgres flexible-server db create --resource-group $ResourceGroup --server-name $Pg --database-name taxi --output none
    az postgres flexible-server db create --resource-group $ResourceGroup --server-name $Pg --database-name mlflow --output none
    $PgHost   = "$Pg.postgres.database.azure.com"
    $DbUrl    = "postgresql://${PgUser}:${PgPassword}@${PgHost}:5432/taxi?sslmode=require"
    $MlflowDb = "postgresql://${PgUser}:${PgPassword}@${PgHost}:5432/mlflow?sslmode=require"

    # 3. STORAGE FOR MLFLOW ARTIFACTS -----------------------------------------------------------------
    Step "Storage account $Sa"
    az storage account create --resource-group $ResourceGroup --name $Sa --location $Location --sku Standard_LRS --output none
    $StConn = az storage account show-connection-string --resource-group $ResourceGroup --name $Sa --query connectionString --output tsv
    az storage container create --name mlflow --account-name $Sa --connection-string $StConn --output none

    # 4. CONTAINER APPS ENVIRONMENT (+ Log Analytics) -------------------------------------------------
    Step "Container Apps environment $Cae"
    az containerapp env create --resource-group $ResourceGroup --name $Cae --location $Location --output none

    # 5. MLFLOW SERVER (internal only: it has no login) -----------------------------------------------
    Step "MLflow server"
    az containerapp create --resource-group $ResourceGroup --name mlflow --environment $Cae --image $Img @Registry `
        --ingress internal --target-port 5000 --min-replicas 1 --max-replicas 1 --cpu 0.5 --memory 1Gi `
        --secrets "backend=$MlflowDb" "storage=$StConn" `
        --env-vars "MLFLOW_BACKEND_STORE_URI=secretref:backend" "AZURE_STORAGE_CONNECTION_STRING=secretref:storage" `
                   "MLFLOW_ARTIFACTS_DESTINATION=wasbs://mlflow@$Sa.blob.core.windows.net/artifacts" `
                   "MLFLOW_SERVER_ALLOWED_HOSTS=mlflow,*.azurecontainerapps.io" `
        --command "sh" --args "deploy/mlflow.sh" --output none

    # 6. JOBS (cron in UTC: 11:00 UTC = 06:00 New York in winter) -------------------------------------
    Step "Jobs: etl, forecast, drift, train, bootstrap"
    $Job = @(
        "--resource-group", $ResourceGroup, "--environment", $Cae, "--image", $Img) + $Registry + @(
        "--cpu", "1", "--memory", "2Gi",
        "--replica-retry-limit", "1", "--parallelism", "1", "--replica-completion-count", "1",
        "--secrets", "db=$DbUrl",
        "--env-vars", "DATABASE_URL=secretref:db", "MLFLOW_TRACKING_URI=http://mlflow",
                      "MLFLOW_ARTIFACT_ROOT=mlflow-artifacts:/", "TZ=America/New_York",
        "--output", "none")
    az containerapp job create --name etl       @Job --replica-timeout 7200  --trigger-type Schedule --cron-expression "0 11 * * *"  --command "sh" --args "deploy/etl.sh"
    az containerapp job create --name forecast  @Job --replica-timeout 3600  --trigger-type Schedule --cron-expression "30 11 * * *" --command "sh" --args "deploy/forecast.sh"
    az containerapp job create --name drift     @Job --replica-timeout 3600  --trigger-type Schedule --cron-expression "0 12 * * *"  --command "sh" --args "deploy/drift.sh"
    az containerapp job create --name train     @Job --replica-timeout 3600  --trigger-type Schedule --cron-expression "0 13 20 * *" --command "sh" --args "deploy/train.sh"
    az containerapp job create --name bootstrap @Job --replica-timeout 14400 --trigger-type Manual --command "sh" --args "deploy/bootstrap.sh"

    # 7. WEB UI (public, no login: it only reads data) ------------------------------------------------
    Step "Web UI"
    az containerapp create --resource-group $ResourceGroup --name ui --environment $Cae --image $Img @Registry `
        --ingress external --target-port 8501 --min-replicas 0 --max-replicas 1 --cpu 0.5 --memory 1Gi `
        --secrets "db=$DbUrl" `
        --env-vars "DATABASE_URL=secretref:db" "MLFLOW_TRACKING_URI=http://mlflow" "TZ=America/New_York" `
        --command "sh" --args "deploy/ui.sh" --output none
    $UiUrl = "https://" + (az containerapp show --resource-group $ResourceGroup --name ui --query properties.configuration.ingress.fqdn --output tsv)

    # 8. FIRST LOAD: wait until MLflow answers, then start the bootstrap ------------------------------
    Step "Waiting for the MLflow server"
    $deadline = (Get-Date).AddMinutes(10)
    do {
        $health = az containerapp revision list --resource-group $ResourceGroup --name mlflow `
            --query "[?properties.active].properties.healthState | [0]" --output tsv
        if ($health -eq "Healthy") { break }
        Start-Sleep -Seconds 15
    } while ((Get-Date) -lt $deadline)
    if ($health -ne "Healthy") { Write-Warning "MLflow is not healthy yet ($health). The bootstrap retries once if it fails." }

    Step "Starting the first load (bootstrap job)"
    az containerapp job start --resource-group $ResourceGroup --name bootstrap --output none

    # SUMMARY -----------------------------------------------------------------------------------------
    Write-Host "`nDeployment done in $([int]((Get-Date) - $started).TotalMinutes) min." -ForegroundColor Green
    Write-Host @"

  Web UI:          $UiUrl
  Resource group:  $ResourceGroup ($Location)

  The first load (ETL -> training -> forecast -> drift) is running; it can take a few hours (job timeout: 4 h).
  Until it is done, the UI shows "Could not read the project data".

  Follow it:  Portal -> $ResourceGroup -> bootstrap -> Execution history -> Console logs
  Status:     az containerapp job execution list --resource-group $ResourceGroup --name bootstrap --output table
  Remove all: ./teardown.ps1
"@
}
catch {
    Write-Host "`nDeployment failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Resources created so far stay in '$ResourceGroup'. Remove them with ./teardown.ps1, fix the cause, then run ./deploy.ps1 again."
    exit 1
}
finally {
    Pop-Location
}