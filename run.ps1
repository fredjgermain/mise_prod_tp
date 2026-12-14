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

function Get-LogsUrl([string]$execution) {
    # Portal link that opens Log Analytics with this execution's console log, query already run.
    # Same format as the portal's "Share -> Copy link to query" (query gzip-compressed, base64); not documented
    # by Microsoft: if it stops working, the fallback is Portal -> job -> Execution history -> Console.
    $PSNativeCommandUseErrorActionPreference = $false
    $ws = az monitor log-analytics workspace list --resource-group $ResourceGroup --query "[0].id" --output tsv 2>$null
    $tenant = az account show --query tenantId --output tsv 2>$null
    $PSNativeCommandUseErrorActionPreference = $true
    if (-not $ws -or -not $tenant) { return $null }
    $query = "ContainerAppConsoleLogs_CL`n| where ContainerGroupName_s startswith `"$execution`"`n" +
             "| project TimeGenerated, Log_s`n| order by TimeGenerated asc"
    $buffer = [IO.MemoryStream]::new()
    $gzip = [IO.Compression.GZipStream]::new($buffer, [IO.Compression.CompressionMode]::Compress)
    $bytes = [Text.Encoding]::UTF8.GetBytes($query)
    $gzip.Write($bytes, 0, $bytes.Length); $gzip.Close()
    $q = [Uri]::EscapeDataString([Convert]::ToBase64String($buffer.ToArray()))
    return "https://portal.azure.com/#@$tenant/blade/Microsoft_Azure_Monitoring_Logs/LogsBlade/resourceId/" +
           [Uri]::EscapeDataString($ws) + "/source/LogsBlade.AnalyticsShareLinkToQuery/q/$q/timespan/P1D"
}

function Show-Links([string]$execution) {
    # printed last, every time: the UI address changes with each new deployment, the logs with each run
    $PSNativeCommandUseErrorActionPreference = $false
    $fqdn = az containerapp show --resource-group $ResourceGroup --name ui --query properties.configuration.ingress.fqdn --output tsv 2>$null
    $PSNativeCommandUseErrorActionPreference = $true
    if ($fqdn) {
        Write-Host "`nWeb UI (reload the page, or click Refresh data, to see the new results)" -ForegroundColor Green
        Write-Host "https://$fqdn" -ForegroundColor Cyan
    }
    $logs = Get-LogsUrl $execution
    Write-Host "`nRun logs of $execution (the lines arrive 2 to 5 minutes late: click Run in the page to refresh)" -ForegroundColor Green
    if ($logs) { Write-Host $logs -ForegroundColor Cyan }
    else { Write-Host "Portal -> $ResourceGroup -> $Job -> Execution history -> $execution -> Console" -ForegroundColor Cyan }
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

    if (-not $Wait) {
        Write-Host "Status: az containerapp job execution list --resource-group $ResourceGroup --name $Job --output table"
        Show-Links $execution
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
        Show-Links $execution
        exit 0
    }
    Write-Host "'$Job' ended with status '$status'. The run logs (link below) show the step and the error." -ForegroundColor Red
    Show-Links $execution
    exit 1
}
catch {
    Write-Host "run.ps1 failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
