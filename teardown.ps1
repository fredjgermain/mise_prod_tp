#Requires -Version 7.3
<#
.SYNOPSIS
    Deletes the whole deployment: the resource group and everything in it (data, MLflow store, images, logs).

.DESCRIPTION
    This can't be undone. Asks for confirmation unless -Yes is given.
    By default it returns right away while Azure deletes in the background (a few minutes); -Wait waits for the end.

.EXAMPLE
    ./teardown.ps1
    ./teardown.ps1 -Yes -Wait
#>
param(
    [string]$ResourceGroup = "rg-taxi-demand",
    [switch]$Yes,
    [switch]$Wait
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

if ((az group exists --name $ResourceGroup) -ne "true") {
    Write-Host "Resource group '$ResourceGroup' doesn't exist: nothing to delete."
    exit 0
}

Write-Host "Resources in '$ResourceGroup':"
az resource list --resource-group $ResourceGroup --query "[].{name:name, type:type}" --output table

if (-not $Yes) {
    Write-Warning "Everything above will be deleted, with the data and the models. This can't be undone."
    $answer = Read-Host "Type the resource group name to confirm"
    if ($answer -ne $ResourceGroup) { Write-Host "Cancelled."; exit 1 }
}

if ($Wait) {
    az group delete --name $ResourceGroup --yes
    Write-Host "Deleted '$ResourceGroup'." -ForegroundColor Green
}
else {
    az group delete --name $ResourceGroup --yes --no-wait
    Write-Host "Deleting '$ResourceGroup' in the background (a few minutes)."
    Write-Host "Check: az group exists --name $ResourceGroup   (false = done)"
}