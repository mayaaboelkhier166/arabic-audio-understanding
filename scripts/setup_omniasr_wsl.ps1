param(
    [string]$Distro = "Ubuntu-24.04"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Convert-WindowsPathToWsl([string]$Path) {
    $full = [System.IO.Path]::GetFullPath($Path)
    if ($full -match '^([A-Za-z]):\\(.*)$') {
        $drive = $Matches[1].ToLower()
        $rest = $Matches[2] -replace '\\','/'
        return "/mnt/$drive/$rest"
    }
    throw "Unsupported path format: $Path"
}

function Get-InstalledWslDistros {
    # wsl -l -q outputs UTF-16LE with embedded null bytes; must strip them
    $raw = & wsl -l -q 2>$null
    if ($LASTEXITCODE -ne 0) {
        return @()
    }
    # Decode as UTF-8 to avoid null-byte issues, then clean
    $clean = [System.Text.Encoding]::UTF8.GetString(
        [System.Text.Encoding]::Unicode.GetBytes($raw)
    ) -replace "`0", ""
    $distros = @($clean -split "`n" | ForEach-Object { $_.Trim() } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    return $distros
}

function Resolve-WslDistro([string]$RequestedDistro) {
    $distros = Get-InstalledWslDistros
    if (-not $distros -or @($distros).Count -eq 0) {
        throw "No WSL distributions found. Install one first (e.g. `wsl --install -d Ubuntu`)."
    }

    if ($distros -contains $RequestedDistro) {
        return $RequestedDistro
    }

    $ubuntuLike = @($distros | Where-Object { $_ -match "^Ubuntu" })
    if ($ubuntuLike.Count -gt 0) {
        Write-Host "[WARN] Requested distro '$RequestedDistro' not found. Using '$($ubuntuLike[0])'."
        return $ubuntuLike[0]
    }

    Write-Host "[WARN] Requested distro '$RequestedDistro' not found. Using '$($distros[0])'."
    return $distros[0]
}

if (-not (Get-Command wsl -ErrorAction SilentlyContinue)) {
    throw "wsl.exe not found. Install WSL first."
}

$installedDistros = Get-InstalledWslDistros
if (-not $installedDistros -or @($installedDistros).Count -eq 0) {
    throw "WSL is not installed. Run in admin PowerShell: wsl --install -d Ubuntu"
}

$resolvedDistro = Resolve-WslDistro $Distro

$projectWin = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$projectWsl = Convert-WindowsPathToWsl $projectWin

Write-Host "[INFO] Running OmniASR setup in WSL distro: $resolvedDistro"
Write-Host "[INFO] Project path: $projectWsl"

& wsl -d $resolvedDistro -- bash -lc "cd '$projectWsl' && bash scripts/setup_omniasr_wsl.sh"
if ($LASTEXITCODE -ne 0) {
    throw "WSL OmniASR setup failed."
}

Write-Host "[OK] WSL OmniASR setup complete."
