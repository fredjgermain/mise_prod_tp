#Requires -Version 7.3
<#
.SYNOPSIS
    Starts a job of the Azure deployment: the first load by default, or one job (ETL, training, forecast, drift).

.DESCRIPTION
    The deployment must exist (./deploy.ps1). The job runs in Azure: closing this window doesn't stop it.
    With -Wait, follows the execution until it ends and returns 0 if it succeeded, 1 otherwise.
    Running a job again is safe: the ETL only adds what is missing, and training registers a new version
    that becomes @champion only if it is better.

.EXAMPLE
    ./run.ps1                     # first load: ETL -> training -> forecast -> drift
    ./run.ps1 -Wait               # same, and follow it until the end
    ./run.ps1 -Job train -Wait    # retrain now
#>
param(
    [ValidateSet("bootstrap", "etl", "forecast", "drift", "train")]
    [string]$Job = "bootstrap",
    [string]$ResourceGroup = "rg-taxi-demand",
    [switch]$Wait,
    [int]$TimeoutMinutes = 300                       # the bootstrap job itself stops after 4 h
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true      # a failing az command stops the script
$AllJobs = "bootstrap", "etl", "forecast", "drift", "train"

function Get-RunningExecutions([string]$name) {
    @(az containerapp job execution list --resource-group $ResourceGroup --name $name `
        --query "[?properties.status=='Running'].name" --output tsv)
}

function Show-UiUrl {
    # the address changes with each new deployment: print it every time
    $PSNativeCommandUseErrorActionPreference = $false
    $fqdn = az containerapp show --resource-group $ResourceGroup --name ui --query properties.configuration.ingress.fqdn --output tsv 2>$null
    $PSNativeCommandUseErrorActionPreference = $true
    if ($fqdn) { Write-Host "Web UI: https://$fqdn" -ForegroundColor Cyan }
}

try {
    if ((az group exists --name $ResourceGroup) -ne "true") {
        throw "Resource group '$ResourceGroup' doesn't exist: run ./deploy.ps1 first."
    }

    # one execution of a job at a time; other jobs running at the same time only get a warning
    $same = Get-RunningExecutions $Job
    if ($same) { throw "'$Job' is already running (execution $($same -join ', ')). Wait for it to end." }
    foreach ($other in $AllJobs | Where-Object { $_ -ne $Job }) {
        if (Get-RunningExecutions $other) { Write-Warning "'$other' is running too: both write to the same database." }
    }

    $execution = az containerapp job start --resource-group $ResourceGroup --name $Job --query name --output tsv
    Write-Host "Started '$Job': execution $execution" -ForegroundColor Green
    Write-Host "Logs: Portal -> $ResourceGroup -> $Job -> Execution history -> $execution -> Console logs (a few minutes late)"

    if (-not $Wait) {
        Write-Host "Status: az containerapp job execution list --resource-group $ResourceGroup --name $Job --output table"
        Show-UiUrl
        exit 0
    }

    Write-Host "Following it (Ctrl+C stops following, not the job):"
    $start = Get-Date
    do {
        Start-Sleep -Seconds 30
        $PSNativeCommandUseErrorActionPreference = $false     # a transient error while polling: just poll again
        $status = az containerapp job execution show --resource-group $ResourceGroup --name $Job `
            --job-execution-name $execution --query properties.status --output tsv 2>$null
        $PSNativeCommandUseErrorActionPreference = $true
        Write-Host ("  {0}  {1}  ({2} min)" -f (Get-Date -Format HH:mm), $status, [int]((Get-Date) - $start).TotalMinutes)
    } while ($status -notin "Succeeded", "Failed", "Stopped", "Degraded" -and (Get-Date) -lt $start.AddMinutes($TimeoutMinutes))

    if ($status -eq "Succeeded") {
        Write-Host "'$Job' succeeded in $([int]((Get-Date) - $start).TotalMinutes) min." -ForegroundColor Green
        Show-UiUrl
        exit 0
    }
    Write-Host "'$Job' ended with status '$status'. The Console logs (see above) show the step and the error." -ForegroundColor Red
    Show-UiUrl
    exit 1
}
catch {
    Write-Host "run.ps1 failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
