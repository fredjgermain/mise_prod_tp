#Requires -Version 7.3
<#
.SYNOPSIS
    Pauses the Azure deployment: stops the apps (ui, mlflow, postgres) and suspends the scheduled jobs.
    Almost no cost while paused (registry and storage only). ./resume.ps1 restarts it.

.DESCRIPTION
    The data in PostgreSQL is LOST: it runs as a container and is not persisted (see README, "Data persistence").
    The MLflow runs and models are lost with it (their artifacts stay in Blob Storage, unused).
    ./resume.ps1 restarts everything and runs the first load again.
    Asks for confirmation unless -Yes. Refuses while a job is running, unless -Force.

.EXAMPLE
    ./pause.ps1
    ./pause.ps1 -Yes
#>
param(
    [string]$ResourceGroup = "rg-taxi-demand",
    [switch]$Yes,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$AppApi = "2026-01-01"                                 # containerApps start/stop
$JobApi = "2026-03-02-preview"                         # jobs suspend/resume (not in the stable API version yet)
$Apps = "ui", "mlflow", "postgres"                     # stop order: readers first, the database last
$Jobs = "bootstrap", "etl", "forecast", "drift", "train"

function Invoke-Action([string]$id, [string]$action, [string]$api) {
    az rest --method post --url "https://management.azure.com$id/${action}?api-version=$api" --output none
}
function Wait-Provisioned([string]$id, [string]$api) {
    for ($i = 0; $i -lt 60; $i++) {
        $p = az rest --method get --url "https://management.azure.com${id}?api-version=$api" --query "properties.{prov:provisioningState, status:runningStatus}" --output json | ConvertFrom-Json
        if ($p.prov -ne "InProgress") { return $p.status }
        Start-Sleep -Seconds 5
    }
    return "still in progress"
}

try {
    if ((az group exists --name $ResourceGroup) -ne "true") { throw "Resource group '$ResourceGroup' doesn't exist: nothing to pause." }

    $running = foreach ($j in $Jobs) {
        if (az containerapp job execution list --resource-group $ResourceGroup --name $j --query "[?properties.status=='Running'].name" --output tsv) { $j }
    }
    if ($running -and -not $Force) { throw "Job(s) running: $($running -join ', '). Wait for them to end, or use -Force." }

    if (-not $Yes) {
        Write-Warning "Pausing stops PostgreSQL: its data and the MLflow runs and models are LOST (not persisted). ./resume.ps1 loads them again."
        if ((Read-Host "Type 'pause' to confirm") -ne "pause") { Write-Host "Cancelled."; exit 1 }
    }

    foreach ($j in $Jobs) {
        $id = az containerapp job show --resource-group $ResourceGroup --name $j --query id --output tsv
        Invoke-Action $id "suspend" $JobApi
        Write-Host ("  job {0,-10} {1}" -f $j, (Wait-Provisioned $id $JobApi))
    }
    foreach ($a in $Apps) {
        $id = az containerapp show --resource-group $ResourceGroup --name $a --query id --output tsv
        Invoke-Action $id "stop" $AppApi
        Write-Host ("  app {0,-10} {1}" -f $a, (Wait-Provisioned $id $AppApi))
    }
    Write-Host "`nPaused. Restart with ./resume.ps1 (then the first load runs again)." -ForegroundColor Green
}
catch {
    Write-Host "pause.ps1 failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Some apps or jobs may already be stopped: ./resume.ps1 restarts everything."
    exit 1
}
