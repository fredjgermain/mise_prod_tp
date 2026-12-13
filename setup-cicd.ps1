#Requires -Version 7.3
<#
.SYNOPSIS
    One-time setup of continuous deployment: lets the GitHub workflow (.github/workflows/ci-cd.yml) update
    the Azure deployment after every push to main, without any password.

.DESCRIPTION
    Creates, in its own resource group (kept by teardown.ps1, free):
      - a user-assigned managed identity, "id-taxi-github";
      - a federated credential on it: only GitHub Actions runs of this repository, on this branch, can sign in as it (OIDC);
      - the Contributor role for it on the deployment's resource group, if the deployment exists
        (otherwise deploy.ps1 grants it when it creates the deployment).
    Then sets the repository variables AZURE_CLIENT_ID, AZURE_TENANT_ID and AZURE_SUBSCRIPTION_ID with the GitHub CLI
    (gh), or prints them to add by hand: GitHub repository -> Settings -> Secrets and variables -> Actions -> Variables.
    These are identifiers, not secrets.

    Requires the Owner role on the subscription (to assign the role), which Azure for Students gives.

.EXAMPLE
    ./setup-cicd.ps1
    ./setup-cicd.ps1 -Repo someone/mise_prod_tp -Branch main
#>
param(
    [string]$Repo = "",                                   # owner/name; default: the git remote "origin", else fredjgermain/mise_prod_tp
    [string]$Branch = "main",
    [string]$ResourceGroup = "rg-taxi-demand",            # the deployment (deploy.ps1)
    [string]$CicdGroup = "rg-taxi-cicd",                  # the identity's own group: survives teardown.ps1
    [string]$Location = ""                                # default: the deployment's region, else swedencentral
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$Identity = "id-taxi-github"

function Grant-Contributor([string]$principalId, [string]$scope) {
    # a new identity can take a minute to be visible to role assignments: retry; "already exists" counts as done
    for ($i = 1; $i -le 6; $i++) {
        $PSNativeCommandUseErrorActionPreference = $false
        $out = az role assignment create --assignee-object-id $principalId --assignee-principal-type ServicePrincipal `
            --role Contributor --scope $scope --output none 2>&1 | Out-String
        $code = $LASTEXITCODE
        $PSNativeCommandUseErrorActionPreference = $true
        if ($code -eq 0 -or $out -match "RoleAssignmentExists") { return }
        Start-Sleep -Seconds 15
    }
    throw "Could not assign the Contributor role: $out"
}

try {
    if (-not $Repo) {
        $url = $null
        try {
            $PSNativeCommandUseErrorActionPreference = $false
            $url = git -C $PSScriptRoot remote get-url origin 2>$null
        } catch { }                                       # git not installed
        finally { $PSNativeCommandUseErrorActionPreference = $true }
        $Repo = if ($url -match "github\.com[:/](?<repo>[^/]+/[^/]+?)(\.git)?$") { $Matches.repo } else { "fredjgermain/mise_prod_tp" }
    }
    $account = az account show --output json | ConvertFrom-Json
    $deployed = (az group exists --name $ResourceGroup) -eq "true"
    if (-not $Location) {
        $Location = if ($deployed) { az group show --name $ResourceGroup --query location --output tsv } else { "swedencentral" }
    }
    Write-Host "Repository: $Repo (branch $Branch)   Subscription: $($account.name)   Region: $Location"

    az group create --name $CicdGroup --location $Location --tags project=taxi-demand purpose=cicd --output none
    $id = az identity create --resource-group $CicdGroup --name $Identity --location $Location --output json | ConvertFrom-Json
    Write-Host "Identity ${Identity}: client id $($id.clientId)"

    # The subject GitHub puts in its token: "repo:owner/name:ref:..." (classic form) or, for repositories using
    # immutable subjects (the default for recent ones), "repo:owner@<owner id>/name@<repo id>:ref:...".
    # One credential for each form, so it works whichever the repository uses (ids from GitHub's public API).
    $branchName = $Branch -replace '[^A-Za-z0-9-]', '-'
    $subjects = [ordered]@{ "github-$branchName" = "repo:${Repo}:ref:refs/heads/$Branch" }
    try {
        $info = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo" -Headers @{ "User-Agent" = "setup-cicd" }
        $owner, $name = $Repo -split "/"
        $subjects["github-$branchName-ids"] = "repo:${owner}@$($info.owner.id)/${name}@$($info.id):ref:refs/heads/$Branch"
    } catch { Write-Warning "Can't read the repository ids from GitHub ($($_.Exception.Message)): classic subject only." }
    $existing = @(az identity federated-credential list --resource-group $CicdGroup --identity-name $Identity --query "[].subject" --output tsv)
    foreach ($credName in $subjects.Keys) {
        $subject = $subjects[$credName]
        if ($subject -notin $existing) {
            az identity federated-credential create --resource-group $CicdGroup --identity-name $Identity --name $credName `
                --issuer "https://token.actions.githubusercontent.com" --subject $subject --audiences "api://AzureADTokenExchange" --output none
        }
        Write-Host "Federated credential: $subject"
    }

    if ($deployed) {
        $scope = az group show --name $ResourceGroup --query id --output tsv
        Grant-Contributor $id.principalId $scope
        Write-Host "Role: Contributor on $ResourceGroup"
    }
    else {
        Write-Host "No deployment yet: deploy.ps1 grants the role when it creates $ResourceGroup."
    }

    $vars = [ordered]@{ AZURE_CLIENT_ID = $id.clientId; AZURE_TENANT_ID = $account.tenantId; AZURE_SUBSCRIPTION_ID = $account.id }
    $gh = Get-Command gh -ErrorAction SilentlyContinue
    if ($gh) {
        foreach ($k in $vars.Keys) { gh variable set $k --body $vars[$k] --repo $Repo }
        Write-Host "GitHub repository variables set on $Repo." -ForegroundColor Green
    }
    else {
        Write-Host "Add these repository variables on GitHub ($Repo -> Settings -> Secrets and variables -> Actions -> Variables):" -ForegroundColor Yellow
        foreach ($k in $vars.Keys) { Write-Host "  $k = $($vars[$k])" }
    }
    Write-Host "`nDone. The next push to $Branch runs the tests, then deploys to Azure if $ResourceGroup exists." -ForegroundColor Green
    Write-Host "Undo: az group delete --name $CicdGroup   (and delete the 3 repository variables)"
}
catch {
    Write-Host "setup-cicd.ps1 failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
