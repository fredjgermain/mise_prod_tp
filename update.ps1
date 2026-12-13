#Requires -Version 7.3
<#
.SYNOPSIS
    Deploys a new version of the code to the existing Azure deployment, without recreating it.

.DESCRIPTION
    Points the jobs, the UI and the MLflow server to an image that GitHub Actions has built and published
    (ghcr.io, job "build" of the CI/CD workflow): by default the tag "main", the last commit of main that passed
    the tests. Nothing is built here: it takes 1 to 2 minutes. The images are deployed by digest (exact image).
    The "postgres" app is never updated: a new revision would start with an empty disk (its data is not
    persisted). The data, the models and the schedules are kept.
    Refuses to run while a job is running, unless -Force.

.EXAMPLE
    ./update.ps1                       # the last tested version of main (push first, wait for the "build" job)
    ./update.ps1 -Tag 6778555          # the version built from a given commit: to roll back (full id, or short in a clone)
#>
param(
    [string]$ResourceGroup = "rg-taxi-demand",
    [string]$Tag = "main",                             # "main" or a commit id
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true      # a failing az command stops the script
$env:PYTHONIOENCODING = "utf-8"                       # Windows: az crashes on some non-ASCII output
$Jobs = "bootstrap", "etl", "forecast", "drift", "train"
$Apps = "mlflow", "ui"                                # never "postgres"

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

try {
    if ((az group exists --name $ResourceGroup) -ne "true") {
        throw "Resource group '$ResourceGroup' doesn't exist: run ./deploy.ps1 first."
    }

    # the image repository the deployment uses, e.g. ghcr.io/owner/taxi-demand (from the "ui" app)
    $current = az containerapp show --resource-group $ResourceGroup --name ui --query "properties.template.containers[0].image" --output tsv
    $repository = $current -replace "@.*$", "" -replace ":[^/:]+$", ""
    if ($repository -notmatch "^ghcr\.io/") {
        throw "This deployment uses '$current', not an image from ghcr.io: it was made by an older deploy.ps1. Run ./teardown.ps1, then ./deploy.ps1."
    }

    # a short commit id: complete it from the local clone (the image tags are full commit ids)
    if ($Tag -match "^[0-9a-f]{7,39}$") {
        $PSNativeCommandUseErrorActionPreference = $false
        $full = git -C $PSScriptRoot rev-parse --verify --quiet "$Tag^{commit}" 2>$null
        $PSNativeCommandUseErrorActionPreference = $true
        if ($full) { $Tag = $full } else { Write-Warning "Can't complete the commit id '$Tag' (not in a clone?): give the full id." }
    }
    $digest = Get-ImageDigest $repository $Tag
    $Img = "$repository@$digest"
    if ($current -eq $Img) {
        Write-Host "Already deployed: ${repository}:$Tag ($digest). Nothing to do." -ForegroundColor Green
        exit 0
    }

    # updating restarts MLflow and changes the jobs' image: not while a job is running
    $running = foreach ($j in $Jobs) {
        if (az containerapp job execution list --resource-group $ResourceGroup --name $j `
                --query "[?properties.status=='Running'].name" --output tsv) { $j }
    }
    if ($running -and -not $Force) {
        throw "Job(s) running: $($running -join ', '). Wait for them to end, or use -Force."
    }

    Write-Host "`n=== Updating the jobs and apps to ${repository}:$Tag ($digest)" -ForegroundColor Cyan
    foreach ($j in $Jobs) {
        az containerapp job update --resource-group $ResourceGroup --name $j --image $Img --only-show-errors --output none
        Write-Host "  job $j"
    }
    foreach ($a in $Apps) {
        az containerapp update --resource-group $ResourceGroup --name $a --image $Img --only-show-errors --output none
        Write-Host "  app $a"
    }

    Write-Host "`nUpdated to ${repository}:$Tag. The next executions use it; run one now with ./run.ps1 -Job <name>." -ForegroundColor Green
    Write-Host "Roll back: ./update.ps1 -Tag <commit id>   (each commit of main that passed the tests has an image)"
}
catch {
    Write-Host "`nUpdate failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "The deployment keeps running; the jobs and apps already updated use the new image, the others the previous one."
    exit 1
}
