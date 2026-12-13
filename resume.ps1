#Requires -Version 7.3
<#
.SYNOPSIS
    Restarts a deployment paused by ./pause.ps1: starts the apps (postgres, mlflow, ui), resumes the scheduled
    jobs, then runs the first load again (PostgreSQL restarted empty: its data is not persisted).

.EXAMPLE
    ./resume.ps1               # restart, then start the first load
    ./resume.ps1 -Wait         # same, and follow the first load until the end
    ./resume.ps1 -NoLoad       # restart only
#>
param(
    [string]$ResourceGroup = "rg-taxi-demand",
    [switch]$Wait,
    [switch]$NoLoad
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$AppApi = "2026-01-01"                                 # containerApps start/stop
$JobApi = "2026-03-02-preview"                         # jobs suspend/resume (not in the stable API version yet)
$Apps = "postgres", "mlflow", "ui"                     # start order: the database first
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
    if ((az group exists --name $ResourceGroup) -ne "true") { throw "Resource group '$ResourceGroup' doesn't exist: run ./deploy.ps1." }

    foreach ($a in $Apps) {
        $id = az containerapp show --resource-group $ResourceGroup --name $a --query id --output tsv
        Invoke-Action $id "start" $AppApi
        Write-Host ("  app {0,-10} {1}" -f $a, (Wait-Provisioned $id $AppApi))
    }
    foreach ($j in $Jobs) {
        $id = az containerapp job show --resource-group $ResourceGroup --name $j --query id --output tsv
        Invoke-Action $id "resume" $JobApi
        Write-Host ("  job {0,-10} {1}" -f $j, (Wait-Provisioned $id $JobApi))
    }

    # the jobs need MLflow, which creates its tables again in the empty database
    Write-Host "Waiting for the MLflow server..."
    $deadline = (Get-Date).AddMinutes(10)
    do {
        $PSNativeCommandUseErrorActionPreference = $false
        $health = az containerapp revision list --resource-group $ResourceGroup --name mlflow `
            --query "[?properties.active].properties.healthState | [0]" --output tsv 2>$null
        $PSNativeCommandUseErrorActionPreference = $true
        if ($health -eq "Healthy") { break }
        Start-Sleep -Seconds 15
    } while ((Get-Date) -lt $deadline)
    if ($health -ne "Healthy") { throw "MLflow is not healthy ($health): check Portal -> mlflow -> Log stream, then ./run.ps1." }

    $ui = az containerapp show --resource-group $ResourceGroup --name ui --query properties.configuration.ingress.fqdn --output tsv
    Write-Host "`nResumed." -ForegroundColor Green
    if ($NoLoad) {
        Write-Host "The database is empty: run ./run.ps1 for the first load."
        Write-Host "Web UI: https://$ui" -ForegroundColor Cyan
        exit 0
    }
    Write-Host "The database is empty: starting the first load (./run.ps1, which prints the UI address at the end)."
    if ($Wait) { & "$PSScriptRoot/run.ps1" -ResourceGroup $ResourceGroup -Wait } else { & "$PSScriptRoot/run.ps1" -ResourceGroup $ResourceGroup }
    exit $LASTEXITCODE
}
catch {
    Write-Host "resume.ps1 failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
