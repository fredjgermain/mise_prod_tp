#Requires -Version 7.3
<#
.SYNOPSIS
    Deploys the taxi demand project to Azure, in one resource group. Then run ./run.ps1 for the first load.

.DESCRIPTION
    Creates a container registry (images built in Azure, no Docker needed), a storage account (MLflow artifacts),
    a Container Apps environment with PostgreSQL (data + MLflow store, internal), the MLflow server (internal),
    the web UI (public), 4 scheduled jobs and the bootstrap job (first load). It starts no job: run ./run.ps1 next.

    PostgreSQL runs as a container, for convenience in a test deployment: its data is NOT persisted and is lost
    if that container restarts. A lasting deployment would use Azure Database for PostgreSQL instead.

    Run it from Azure Cloud Shell (PowerShell), or from a machine with the Azure CLI after `az login`.
    Meant for a new deployment: if the resource group already exists, run ./teardown.ps1 first.

.PARAMETER Location
    Azure region. Default: chosen automatically. If the subscription has an "allowed regions" policy
    (e.g. Azure for Students), the first of $PreferredLocations that it allows, otherwise its first allowed region;
    without such a policy, swedencentral. List the allowed regions:
    az policy assignment list --disable-scope-strict-match --query "[].parameters.listOfAllowedLocations.value[]" --output tsv

.PARAMETER Repo
    Source of the images: a public Git repository, "https://github.com/owner/repo.git#branch-or-tag".
    Default: the GitHub repository of this clone (git remote "origin"), branch main; outside a clone (only the
    scripts were downloaded), https://github.com/fredjgermain/mise_prod_tp.git#main. So the deployment is
    what is on GitHub: local changes that are not pushed are NOT included (use -Local for them).

.PARAMETER Local
    Build the images from the files of this folder instead (no push needed).

.EXAMPLE
    ./deploy.ps1                                  # what is on GitHub, branch main
    ./deploy.ps1 -Repo https://github.com/fredjgermain/mise_prod_tp.git#v1.0    # a tag
    ./deploy.ps1 -Local                           # the local files
    ./deploy.ps1 -Location francecentral
#>
param(
    [string]$Location = "",                               # empty: chosen automatically (see .PARAMETER Location)
    [string]$ResourceGroup = "rg-taxi-demand",
    [string]$Repo = "",                                   # empty: this clone's GitHub repository, branch main
    [switch]$Local                                        # build from this folder instead
)

$PreferredLocations = @("swedencentral", "francecentral", "canadacentral", "eastus2")    # tried in this order

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true      # a failing az command stops the script
$env:PYTHONIOENCODING = "utf-8"                       # Windows: az crashes on some characters of the build logs
Push-Location $PSScriptRoot                           # the image is built from the repository root
$started = Get-Date

function Step([string]$text) { Write-Host "`n=== $text ($([int]((Get-Date) - $started).TotalMinutes) min)" -ForegroundColor Cyan }
$DefaultRepo = "https://github.com/fredjgermain/mise_prod_tp.git#main"   # when the scripts aren't in a git clone

function Resolve-Repo([string]$repo, [bool]$local) {
    # Source of the images: "" = this folder; otherwise a Git URL "https://...git#branch-or-tag".
    # Default: the GitHub repository of this clone (git remote "origin"), branch main;
    # outside a clone (only the scripts were downloaded): $DefaultRepo.
    if ($local) { return "" }
    if (-not $repo) {
        $url = $null
        try {
            $PSNativeCommandUseErrorActionPreference = $false
            $url = git -C $PSScriptRoot remote get-url origin 2>$null
        } catch { }                                       # git not installed
        finally { $PSNativeCommandUseErrorActionPreference = $true }
        if ($url -match "^https://") { $repo = ($url -replace "\.git$", "") + ".git#main" }
        elseif ($url -match "^git@github\.com:(?<path>.+?)(\.git)?$") { $repo = "https://github.com/$($Matches.path).git#main" }
        else { Write-Host "Not in a git clone: using $DefaultRepo"; $repo = $DefaultRepo }
    }
    if ($repo -notmatch "^https://") { throw "-Repo must be an https Git URL, e.g. https://github.com/owner/repo.git#main" }
    if ($repo -notmatch "#") { $repo += "#main" }
    return $repo
}
function New-RandomString([int]$length) { -join ((97..122) + (48..57) | Get-Random -Count $length | ForEach-Object { [char]$_ }) }

try {
    # 0. CHECKS ---------------------------------------------------------------------------------------
    Step "Checking the Azure CLI and the subscription"
    $subscription = az account show --query name --output tsv
    Write-Host "Subscription: $subscription"

    # region: must be allowed by the subscription's policy, if it has one (Azure for Students does)
    $allowed = @(az policy assignment list --disable-scope-strict-match `
        --query "[].parameters.listOfAllowedLocations.value[]" --output tsv)
    if (-not $Location) {
        $Location = if ($allowed) { ($PreferredLocations | Where-Object { $_ -in $allowed } | Select-Object -First 1) ?? $allowed[0] }
                    else { $PreferredLocations[0] }
        Write-Host "Region: $Location (automatic; ./deploy.ps1 -Location <region> to choose another)"
    }
    elseif ($allowed -and $Location -notin $allowed) {
        throw "Region '$Location' is not allowed by this subscription's policy. Allowed: $($allowed -join ', ')"
    }
    else {
        Write-Host "Region: $Location"
    }
    if ($allowed) { Write-Host "Allowed by policy: $($allowed -join ', ')" }

    if ((az group exists --name $ResourceGroup) -eq "true") {
        throw "Resource group '$ResourceGroup' already exists. Run ./teardown.ps1 first, or use -ResourceGroup <other name>."
    }
    az extension add --name containerapp --upgrade --only-show-errors
    foreach ($ns in "Microsoft.App", "Microsoft.OperationalInsights", "Microsoft.ContainerRegistry",
                    "Microsoft.Storage") {
        az provider register --namespace $ns --wait --only-show-errors
    }

    # NAMES: registry and storage names must be unique in all of Azure ------------------
    $suffix = New-RandomString 8
    $Acr = "acrtaxi$suffix"
    $Sa  = "sttaxi$suffix"
    $Cae = "cae-taxi"
    $Tag = "v$(Get-Date -Format yyyyMMddHHmm)"
    $Img = "$Acr.azurecr.io/taxi:$Tag"
    $PgUser = "taxiadmin"
    $PgPassword = "Tx" + (New-RandomString 22) + "9Z"   # letters and digits only (safe in a URL), stored only as Azure secrets
    $PgImg = "$Acr.azurecr.io/postgres-taxi:$Tag"
    # "postgres" is the container app below: other apps of the environment reach it by its name
    $DbUrl    = "postgresql://${PgUser}:${PgPassword}@postgres:5432/taxi?sslmode=disable"
    $MlflowDb = "postgresql://${PgUser}:${PgPassword}@postgres:5432/mlflow?sslmode=disable"

    # 1. RESOURCE GROUP -------------------------------------------------------------------------------
    Step "Resource group $ResourceGroup in $Location"
    az group create --name $ResourceGroup --location $Location --tags project=taxi-demand --output none

    # 2. REGISTRY AND IMAGES --------------------------------------------------------------------------
    Step "Container registry $Acr and image builds (in Azure)"
    az acr create --resource-group $ResourceGroup --name $Acr --location $Location --sku Basic --admin-enabled true --output none
    $Repo = Resolve-Repo $Repo $Local
    $Context, $PgContext = if ($Repo) { $Repo, "${Repo}:deploy/postgres" } else { ".", "deploy/postgres" }
    Write-Host "Source: $(if ($Repo) { "$Repo (local changes not pushed are not included; -Local to build this folder)" } else { 'this folder' })"
    az acr build --registry $Acr --image "taxi:$Tag" $Context
    az acr build --registry $Acr --image "postgres-taxi:$Tag" $PgContext
    $AcrUser = az acr credential show --name $Acr --query username --output tsv
    $AcrPass = az acr credential show --name $Acr --query "passwords[0].value" --output tsv
    $Registry = @("--registry-server", "$Acr.azurecr.io", "--registry-username", $AcrUser, "--registry-password", $AcrPass)

    # 3. STORAGE FOR MLFLOW ARTIFACTS -----------------------------------------------------------------
    Step "Storage account $Sa"
    az storage account create --resource-group $ResourceGroup --name $Sa --location $Location --sku Standard_LRS --output none
    $StConn = az storage account show-connection-string --resource-group $ResourceGroup --name $Sa --query connectionString --output tsv
    az storage container create --name mlflow --account-name $Sa --connection-string $StConn --output none

    # 4. CONTAINER APPS ENVIRONMENT (+ Log Analytics) -------------------------------------------------
    Step "Container Apps environment $Cae (5 to 10 min)"
    # WorkloadProfiles (Consumption profile, same pay-per-use billing): the CLI's default is now "Express",
    # which refuses TCP ingress, needed by the PostgreSQL container.
    # log-analytics: keeps the "Console logs" of the portal (the CLI default changes to azure-monitor in 2.93).
    # --no-wait + polling: a dropped connection during this long operation doesn't stop the deployment.
    az containerapp env create --resource-group $ResourceGroup --name $Cae --location $Location `
        --environment-mode WorkloadProfiles --logs-destination log-analytics --no-wait --output none
    $deadline = (Get-Date).AddMinutes(30)
    do {
        Start-Sleep -Seconds 20
        $PSNativeCommandUseErrorActionPreference = $false     # a transient error while polling: just poll again
        $state = az containerapp env show --resource-group $ResourceGroup --name $Cae `
            --query properties.provisioningState --output tsv 2>$null
        $PSNativeCommandUseErrorActionPreference = $true
        Write-Host "  environment: $state"
    } while ($state -notin "Succeeded", "Failed", "Canceled" -and (Get-Date) -lt $deadline)
    if ($state -ne "Succeeded") { throw "The Container Apps environment is not ready (state: $state)." }

    # 5. POSTGRESQL, as a container (convenience for testing: NOT persisted) --------------------------
    #    Exactly 1 replica, internal TCP only. Its data is on the container disk: a restart of this app
    #    (crash, Azure maintenance, update) empties both databases, then run the bootstrap job again.
    Step "PostgreSQL (container, internal)"
    az containerapp create --resource-group $ResourceGroup --name postgres --environment $Cae --image $PgImg @Registry `
        --ingress internal --transport tcp --target-port 5432 --exposed-port 5432 `
        --min-replicas 1 --max-replicas 1 --cpu 0.5 --memory 1Gi `
        --secrets "pgpass=$PgPassword" `
        --env-vars "POSTGRES_USER=$PgUser" "POSTGRES_PASSWORD=secretref:pgpass" "POSTGRES_DB=taxi" `
        --output none

    # 6. MLFLOW SERVER (internal only: it has no login) -----------------------------------------------
    Step "MLflow server"
    #    1 vCPU / 2 GiB: with 1 GiB the server reached ~950 MB and was killed (exit 137, out of memory)
    az containerapp create --resource-group $ResourceGroup --name mlflow --environment $Cae --image $Img @Registry `
        --ingress internal --target-port 5000 --min-replicas 1 --max-replicas 1 --cpu 1 --memory 2Gi `
        --secrets "backend=$MlflowDb" "storage=$StConn" `
        --env-vars "MLFLOW_BACKEND_STORE_URI=secretref:backend" "AZURE_STORAGE_CONNECTION_STRING=secretref:storage" `
                   "MLFLOW_ARTIFACTS_DESTINATION=wasbs://mlflow@$Sa.blob.core.windows.net/artifacts" `
                   "MLFLOW_SERVER_ALLOWED_HOSTS=mlflow,*.azurecontainerapps.io" `
        --command "sh" --args "deploy/mlflow.sh" --output none

    # 7. JOBS (cron in UTC: 11:00 UTC = 06:00 New York in winter) -------------------------------------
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

    # 8. WEB UI (public, no login: it only reads data) ------------------------------------------------
    Step "Web UI"
    az containerapp create --resource-group $ResourceGroup --name ui --environment $Cae --image $Img @Registry `
        --ingress external --target-port 8501 --min-replicas 0 --max-replicas 1 --cpu 0.5 --memory 1Gi `
        --secrets "db=$DbUrl" `
        --env-vars "DATABASE_URL=secretref:db" "MLFLOW_TRACKING_URI=http://mlflow" "TZ=America/New_York" `
        --command "sh" --args "deploy/ui.sh" --output none
    $UiUrl = "https://" + (az containerapp show --resource-group $ResourceGroup --name ui --query properties.configuration.ingress.fqdn --output tsv)

    # CI/CD: if the GitHub deployment identity exists (./setup-cicd.ps1), let it update this resource group
    $PSNativeCommandUseErrorActionPreference = $false
    $cicd = az identity show --resource-group rg-taxi-cicd --name id-taxi-github --query principalId --output tsv 2>$null
    $PSNativeCommandUseErrorActionPreference = $true
    if ($cicd) {
        Step "CI/CD: Contributor role for the GitHub identity"
        az role assignment create --assignee-object-id $cicd --assignee-principal-type ServicePrincipal --role Contributor `
            --scope (az group show --name $ResourceGroup --query id --output tsv) --output none
    }

    # 9. WAIT FOR MLFLOW: the jobs need it --------------------------------------------------------------
    Step "Waiting for the MLflow server"
    $deadline = (Get-Date).AddMinutes(10)
    do {
        $PSNativeCommandUseErrorActionPreference = $false     # a transient error while polling: just poll again
        $health = az containerapp revision list --resource-group $ResourceGroup --name mlflow `
            --query "[?properties.active].properties.healthState | [0]" --output tsv 2>$null
        $PSNativeCommandUseErrorActionPreference = $true
        if ($health -eq "Healthy") { break }
        Start-Sleep -Seconds 15
    } while ((Get-Date) -lt $deadline)
    if ($health -ne "Healthy") { Write-Warning "MLflow is not healthy yet ($health). Check Portal -> mlflow -> Log stream before ./run.ps1." }

    # SUMMARY -----------------------------------------------------------------------------------------
    Write-Host "`nDeployment done in $([int]((Get-Date) - $started).TotalMinutes) min." -ForegroundColor Green
    Write-Host @"

  Web UI:          $UiUrl
  Resource group:  $ResourceGroup ($Location)

  Next, the first load (ETL -> training -> forecast -> drift, a few hours):
      ./run.ps1          starts it; ./run.ps1 -Wait also follows it until the end
  Until it is done, the UI shows "Could not read the project data".

  Later:      ./run.ps1 -Job <etl|train|forecast|drift>   run one job now
              ./update.ps1                               deploy a new version of the code
              ./teardown.ps1                             remove everything

  PostgreSQL runs as a container and is not persisted: if the "postgres" app restarts, the data is lost;
  then run ./run.ps1 again. update.ps1 never touches the "postgres" app.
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