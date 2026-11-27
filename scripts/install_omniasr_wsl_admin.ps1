param(
    [string]$Distro = "Ubuntu"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Assert-Admin {
    $currentIdentity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($currentIdentity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "Run this script in an Administrator PowerShell window."
    }
}

Assert-Admin

Write-Host "[1/5] Enabling WSL feature..."
dism /online /Enable-Feature /FeatureName:Microsoft-Windows-Subsystem-Linux /All /NoRestart

Write-Host "[2/5] Enabling Virtual Machine Platform..."
dism /online /Enable-Feature /FeatureName:VirtualMachinePlatform /All /NoRestart

Write-Host "[3/5] Setting WSL 2 as default..."
wsl --set-default-version 2

Write-Host "[4/5] Installing distro: $Distro ..."
wsl --install -d $Distro

Write-Host "[5/5] Installation commands completed."
Write-Host "If prompted, restart Windows now."
Write-Host ""
Write-Host "After restart, run from project root:"
Write-Host "  .\scripts\setup_omniasr_wsl.ps1"
Write-Host "  .\scripts\run_omniasr_eval_wsl.ps1 -MaxSamples 20"
