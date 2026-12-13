#Requires -Version 7.3
<#
.SYNOPSIS
    Deploys the taxi demand project to Azure, in one resource group. Then run ./run.ps1 for the first load.

.DESCRIPTION
    Uses the images that GitHub Actions builds and publishes on each push to main (ghcr.io, public: no registry,
    no build and no Docker needed here). Creates a storage account (MLflow artifacts),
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

.PARAMETER Tag
    Image tag to deploy: "main" (default, the last commit of main that passed the tests) or a commit id.

.PARAMETER Images
    Where the images are: ghcr.io/<owner>. Default: the owner of this clone's GitHub repository (git remote
    "origin"); outside a clone (only the scripts were downloaded), ghcr.io/fredjgermain.

.EXAMPLE
    ./deploy.ps1                                  # the last tested version of main
    ./deploy.ps1 -Tag 6778555a1b2c...             # the version built from a given commit
    ./deploy.ps1 -Location francecentral
#>
param(
    [string]$Location = "",                               # empty: chosen automatically (see .PARAMETER Location)
    [string]$ResourceGroup = "rg-taxi-demand",
    [string]$Tag = "main",
    [string]$Images = ""                                  # empty: ghcr.io/<owner of this clone's GitHub repository>
)

$PreferredLocations = @("swedencentral", "francecentral", "canadacentral", "eastus2")    # tried in this order

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true      # a failing az command stops the script
$env:PYTHONIOENCODING = "utf-8"                       # Windows: az crashes on some non-ASCII output
$started = Get-Date

function Step([string]$text) { Write-Host "`n=== $text ($([int]((Get-Date) - $started).TotalMinutes) min)" -ForegroundColor Cyan }
$DefaultImages = "ghcr.io/fredjgermain"                # when the scripts aren't in a git clone

function Get-ImagePrefix {
    # Where GitHub Actions publishes the images: ghcr.io/<owner of this clone's GitHub repository>, lowercase.
    $url = $null
    try {
        $PSNativeCommandUseErrorActionPreference = $false
        $url = git -C $PSScriptRoot remote get-url origin 2>$null
    } catch { }                                           # git not installed
    finally { $PSNativeCommandUseErrorActionPreference = $true }
    if ($url -match "github\.com[:/](?<owner>[^/]+)/") { return "ghcr.io/$($Matches.owner.ToLower())" }
    Write-Host "Not in a git clone of a GitHub repository: using $DefaultImages"
    return $DefaultImages
}
function Get-ImageDigest([string]$repository, [string]$tag) {
    # Digest (sha256:...) of a PUBLIC image on ghcr.io, read anonymously, as Azure will pull it.
    # Deploying by digest pins the exact image; this also fails early if the image is missing or private.
    $path = $repository -replace "^ghcr\.io/", ""
    try {
        $token = (Invoke-RestMethod -Uri "https://ghcr.io/token?scope=repository:${path}:pull").token
        $accept = "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, " +
                  "application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json"
        $r = Invoke-WebRequest -Method Head -Uri "https://ghcr.io/v2/$path/manifests/$tag" `
            -Headers @{ Authorization = "Bearer $token"; Accept = $accept }
        $digest = [string]($r.Headers["Docker-Content-Digest"] | Select-Object -First 1)
        if (-not $digest) { throw "no digest" }
        return $digest
    }
    catch {
        throw ("Image ${repository}:$tag not found, or not public. The images are built by GitHub Actions (job 'build') " +
               "on each push to main, tagged with the commit id and 'main'. The first time, make both packages public: " +
               "GitHub -> Packages -> taxi-demand and taxi-demand-postgres -> Package settings -> Change visibility -> Public.")
    }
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

    # images: published by GitHub Actions; checked before anything is created
    if (-not $Images) { $Images = Get-ImagePrefix }
    $Img   = "$Images/taxi-demand@" + (Get-ImageDigest "$Images/taxi-demand" $Tag)
    $PgImg = "$Images/taxi-demand-postgres@" + (Get-ImageDigest "$Images/taxi-demand-postgres" $Tag)
    Write-Host "Images: $Images/taxi-demand:$Tag and taxi-demand-postgres:$Tag (public, built by GitHub Actions)"

    if ((az group exists --name $ResourceGroup) -eq "true") {
        throw "Resource group '$ResourceGroup' already exists. Run ./teardown.ps1 first, or use -ResourceGroup <other name>."
    }
    az extension add --name containerapp --upgrade --only-show-errors
    # Azure for Students: 1 Container Apps environment per region; one being deleted still counts
    $others = @(az containerapp env list --query "[].{name:name, rg:resourceGroup, loc:location, state:properties.provisioningState}" --output json |
        ConvertFrom-Json | Where-Object { ($_.loc -replace " ", "").ToLower() -eq $Location })
    if ($others) {
        Write-Warning ("Container Apps environment(s) already in ${Location}: " + (($others | ForEach-Object { "$($_.name) ($($_.rg), $($_.state))" }) -join ", ") +
            ". Some subscriptions (Azure for Students) allow only one per region: delete it first, wait for its deletion to end, or use -Location <other region>.")
    }
    foreach ($ns in "Microsoft.App", "Microsoft.OperationalInsights", "Microsoft.Storage") {
        az provider register --namespace $ns --wait --only-show-errors
    }

    # NAMES: the storage account name must be unique in all of Azure ---------------------------------
    $Sa  = "sttaxi$(New-RandomString 8)"
    $Cae = "cae-taxi"
    $PgUser = "taxiadmin"
    $PgPassword = "Tx" + (New-RandomString 22) + "9Z"   # letters and digits only (safe in a URL), stored only as Azure secrets
    # "postgres" is the container app below: other apps of the environment reach it by its name
    $DbUrl    = "postgresql://${PgUser}:${PgPassword}@postgres:5432/taxi?sslmode=disable"
    $MlflowDb = "postgresql://${PgUser}:${PgPassword}@postgres:5432/mlflow?sslmode=disable"

    # 1. RESOURCE GROUP -------------------------------------------------------------------------------
    Step "Resource group $ResourceGroup in $Location"
    az group create --name $ResourceGroup --location $Location --tags project=taxi-demand --output none

    # 2. STORAGE FOR MLFLOW ARTIFACTS -----------------------------------------------------------------
    Step "Storage account $Sa"
    az storage account create --resource-group $ResourceGroup --name $Sa --location $Location --sku Standard_LRS --output none
    $StConn = az storage account show-connection-string --resource-group $ResourceGroup --name $Sa --query connectionString --output tsv
    az storage container create --name mlflow --account-name $Sa --connection-string $StConn --output none

    # 3. CONTAINER APPS ENVIRONMENT (+ Log Analytics) -------------------------------------------------
    Step "Container Apps environment $Cae (about 13 min)"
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

    # 4. POSTGRESQL, as a container (convenience for testing: NOT persisted) --------------------------
    #    Exactly 1 replica, internal TCP only. Its data is on the container disk: a restart of this app
    #    (crash, Azure maintenance, update) empties both databases, then run the bootstrap job again.
    Step "PostgreSQL (container, internal)"
    az containerapp create --resource-group $ResourceGroup --name postgres --environment $Cae --image $PgImg `
        --ingress internal --transport tcp --target-port 5432 --exposed-port 5432 `
        --min-replicas 1 --max-replicas 1 --cpu 0.5 --memory 1Gi `
        --secrets "pgpass=$PgPassword" `
        --env-vars "POSTGRES_USER=$PgUser" "POSTGRES_PASSWORD=secretref:pgpass" "POSTGRES_DB=taxi" `
        --output none

    # 5. MLFLOW SERVER (internal only: it has no login) -----------------------------------------------
    Step "MLflow server"
    #    1 vCPU / 2 GiB: with 1 GiB the server reached ~950 MB and was killed (exit 137, out of memory)
    az containerapp create --resource-group $ResourceGroup --name mlflow --environment $Cae --image $Img `
        --ingress internal --target-port 5000 --min-replicas 1 --max-replicas 1 --cpu 1 --memory 2Gi `
        --secrets "backend=$MlflowDb" "storage=$StConn" `
        --env-vars "MLFLOW_BACKEND_STORE_URI=secretref:backend" "AZURE_STORAGE_CONNECTION_STRING=secretref:storage" `
                   "MLFLOW_ARTIFACTS_DESTINATION=wasbs://mlflow@$Sa.blob.core.windows.net/artifacts" `
                   "MLFLOW_SERVER_ALLOWED_HOSTS=mlflow,*.azurecontainerapps.io" `
        --command "sh" --args "deploy/mlflow.sh" --output none

    # 6. JOBS (cron in UTC: 11:00 UTC = 06:00 New York in winter) -------------------------------------
    Step "Jobs: etl, forecast, drift, train, bootstrap"
    $Job = @(
        "--resource-group", $ResourceGroup, "--environment", $Cae, "--image", $Img,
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
    az containerapp create --resource-group $ResourceGroup --name ui --environment $Cae --image $Img `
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

    # 8. WAIT FOR MLFLOW: the jobs need it --------------------------------------------------------------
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
  Images:          $Images/taxi-demand:$Tag

  Next, the first load (ETL -> training -> forecast -> drift, a few minutes):
      ./run.ps1          starts it; ./run.ps1 -Wait also follows it until the end
  Until it is done, the UI shows "Could not read the project data".

  Later:      ./run.ps1 -Job <etl|train|forecast|drift>   run one job now
              ./update.ps1                               deploy the last tested version of main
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