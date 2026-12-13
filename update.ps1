#Requires -Version 7.3
<#
.SYNOPSIS
    Deploys a new version of the code to the existing Azure deployment, without recreating it.

.DESCRIPTION
    Builds a new image from this folder (in Azure, no Docker needed), then points the jobs, the UI and the
    MLflow server to it. The "postgres" app is never updated: a new revision would start with an empty disk
    (its data is not persisted). The data, the models and the schedules are kept.
    Refuses to run while a job is running, unless -Force.

.EXAMPLE
    ./update.ps1                       # build the local code and deploy it
    ./update.ps1 -Repo https://github.com/fredjgermain/mise_prod_tp.git#main    # build what is on GitHub
    ./update.ps1 -Tag v202612121530    # roll back to an image already built (no build)
#>
param(
    [string]$ResourceGroup = "rg-taxi-demand",
    [string]$Tag = "",                                 # empty: build a new image; otherwise use this existing tag
    [string]$Repo = "",                                # empty: build from this folder; else a Git URL "url#branch-or-tag"
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true      # a failing az command stops the script
$env:PYTHONIOENCODING = "utf-8"                       # Windows: az crashes on some characters of the build logs
Push-Location $PSScriptRoot                           # the image is built from the repository root
$Jobs = "bootstrap", "etl", "forecast", "drift", "train"
$Apps = "mlflow", "ui"                                # never "postgres"

try {
    if ((az group exists --name $ResourceGroup) -ne "true") {
        throw "Resource group '$ResourceGroup' doesn't exist: run ./deploy.ps1 first."
    }
    $Acr = az acr list --resource-group $ResourceGroup --query "[0].name" --output tsv
    if (-not $Acr) { throw "No container registry in '$ResourceGroup'." }

    # updating restarts MLflow and changes the jobs' image: not while a job is running
    $running = foreach ($j in $Jobs) {
        if (az containerapp job execution list --resource-group $ResourceGroup --name $j `
                --query "[?properties.status=='Running'].name" --output tsv) { $j }
    }
    if ($running -and -not $Force) {
        throw "Job(s) running: $($running -join ', '). Wait for them to end, or use -Force."
    }

    if ($Tag) {
        $tags = @(az acr repository show-tags --name $Acr --repository taxi --output tsv)
        if ($Tag -notin $tags) { throw "Tag '$Tag' not found. Available: $($tags -join ', ')" }
        Write-Host "Using the existing image taxi:$Tag (no build)."
    }
    else {
        $Tag = "v$(Get-Date -Format yyyyMMddHHmm)"
        if ($Repo -and $Repo -notmatch "^https://") { throw "-Repo must be an https Git URL, e.g. https://github.com/owner/repo.git#main" }
        $Context = if (-not $Repo) { "." } elseif ($Repo -match "#") { $Repo } else { "$Repo#main" }
        Write-Host "`n=== Building taxi:$Tag from $(if ($Repo) { $Context } else { 'the local code' }) (in Azure)" -ForegroundColor Cyan
        az acr build --registry $Acr --image "taxi:$Tag" $Context
    }
    $Img = "$Acr.azurecr.io/taxi:$Tag"

    Write-Host "`n=== Updating the jobs and apps to taxi:$Tag" -ForegroundColor Cyan
    foreach ($j in $Jobs) {
        az containerapp job update --resource-group $ResourceGroup --name $j --image $Img --only-show-errors --output none
        Write-Host "  job $j"
    }
    foreach ($a in $Apps) {
        az containerapp update --resource-group $ResourceGroup --name $a --image $Img --only-show-errors --output none
        Write-Host "  app $a"
    }

    Write-Host "`nUpdated to taxi:$Tag. The next executions use it; run one now with ./run.ps1 -Job <name>." -ForegroundColor Green
    Write-Host "Roll back: ./update.ps1 -Tag <previous tag>   (list: az acr repository show-tags --name $Acr --repository taxi --output table)"
}
catch {
    Write-Host "`nUpdate failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "The deployment keeps running; the jobs and apps already updated use the new image, the others the previous one."
    exit 1
}
finally {
    Pop-Location
}
