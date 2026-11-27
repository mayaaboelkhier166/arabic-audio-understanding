param(
    [string]$Distro = "Ubuntu",
    [string]$DatasetPath = "",
    [int]$MaxSamples = 20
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
    $lines = & wsl -l -q 2>$null
    if ($LASTEXITCODE -ne 0) {
        return @()
    }
    return @($lines | ForEach-Object { "$_".Trim() } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
}

function Resolve-WslDistro([string]$RequestedDistro) {
    $distros = Get-InstalledWslDistros
    if (-not $distros -or $distros.Count -eq 0) {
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

$projectWin = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$defaultDataset = Join-Path $projectWin "data\local\arabic_tts_eval_sample.csv"
if ([string]::IsNullOrWhiteSpace($DatasetPath)) {
    $DatasetPath = $defaultDataset
}
if (-not (Test-Path -LiteralPath $DatasetPath)) {
    throw "Dataset not found: $DatasetPath"
}

$projectWsl = Convert-WindowsPathToWsl $projectWin
$datasetWsl = Convert-WindowsPathToWsl $DatasetPath
$resolvedDistro = Resolve-WslDistro $Distro

Write-Host "[INFO] Running OmniASR evaluation in WSL distro: $resolvedDistro"
Write-Host "[INFO] Dataset: $datasetWsl"

$cmd = @"
cd '$projectWsl'
export MAX_SAMPLES='$MaxSamples'
bash scripts/run_omniasr_eval_wsl.sh '$datasetWsl'
"@

& wsl -d $resolvedDistro -- bash -lc $cmd
if ($LASTEXITCODE -ne 0) {
    throw "WSL OmniASR evaluation failed."
}

Write-Host "[OK] OmniASR evaluation completed."
