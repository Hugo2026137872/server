param(
    [string]$ModelRepoPath = ((Join-Path $env:USERPROFILE "Downloads/model-hme100k") -replace "\\", "/"),
    [ValidateSet("qwen", "keras")]
    [string]$Backend = "qwen",
    [switch]$OpenFirewall,
    [switch]$SkipStart
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "[1/5] Checking NVIDIA GPU driver..." -ForegroundColor Cyan
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Warning "nvidia-smi not found. Install the latest NVIDIA driver before running the GPU OCR container."
} else {
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
}

Write-Host "[2/5] Checking WSL2..." -ForegroundColor Cyan
$wslOk = $true
try {
    $null = wsl --status 2>$null
    if ($LASTEXITCODE -ne 0) { $wslOk = $false }
} catch {
    $wslOk = $false
}
if (-not $wslOk) {
    Write-Host "WSL2 is not enabled. Running 'wsl --install'..." -ForegroundColor Yellow
    wsl --install
    Write-Host "Please reboot Windows to finish WSL2 setup, then re-run this script." -ForegroundColor Yellow
    exit 0
}

Write-Host "[3/5] Checking Docker Desktop..." -ForegroundColor Cyan
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    # Refresh PATH from Machine/User registry and check standard Docker Desktop bin folders
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machinePath;$userPath"

    $candidateDirs = @(
        "C:\Program Files\Docker\Docker\resources\bin",
        (Join-Path $env:LOCALAPPDATA "Programs\Docker\Docker\resources\bin")
    )
    foreach ($dir in $candidateDirs) {
        if ((Test-Path (Join-Path $dir "docker.exe")) -and ($env:Path -notlike "*$dir*")) {
            $env:Path = "$dir;$env:Path"
        }
    }
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "Installing Docker Desktop via winget..." -ForegroundColor Yellow
        winget install -e --id Docker.DockerDesktop --accept-package-agreements --accept-source-agreements
        Write-Host "Docker Desktop installed. Launch Docker Desktop, wait until it is running, then re-run this script." -ForegroundColor Yellow
        exit 0
    } else {
        Write-Error "Docker is not installed and winget is unavailable. Install Docker Desktop from https://www.docker.com/products/docker-desktop/"
        exit 1
    }
}

$null = docker info 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker daemon is not running. Start Docker Desktop and wait until it shows 'Engine running', then re-run this script."
    exit 1
}

Write-Host "[4/5] Configuring .env..." -ForegroundColor Cyan
$normalizedPath = ($ModelRepoPath -replace '\\', '/').TrimEnd('/')
if (-not (Test-Path -LiteralPath $normalizedPath)) {
    Write-Error "MODEL_REPO_PATH '$normalizedPath' does not exist. Pass -ModelRepoPath 'C:/path/to/model-hme100k'."
    exit 1
}

if (-not (Test-Path -LiteralPath ".env")) {
    Copy-Item ".env.example" ".env"
}

$hfHubDir = Join-Path $normalizedPath "data/hf_cache/hub"
$hfOffline = "0"
if ((Test-Path -LiteralPath $hfHubDir) -and ((Get-ChildItem -LiteralPath $hfHubDir -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0)) {
    $hfOffline = "1"
}

$envLines = Get-Content ".env"
function Set-EnvLine {
    param([string[]]$Lines, [string]$Key, [string]$Value)
    $updated = $false
    $result = foreach ($line in $Lines) {
        if ($line -match "^$([regex]::Escape($Key))=") {
            $updated = $true
            "$Key=$Value"
        } else {
            $line
        }
    }
    if (-not $updated) {
        $result += "$Key=$Value"
    }
    return $result
}

$envLines = Set-EnvLine -Lines $envLines -Key "MODEL_REPO_PATH" -Value $normalizedPath
$envLines = Set-EnvLine -Lines $envLines -Key "OCR_BACKEND" -Value $Backend
$envLines = Set-EnvLine -Lines $envLines -Key "HF_HUB_OFFLINE" -Value $hfOffline
Set-Content -Path ".env" -Value $envLines -Encoding UTF8

if ($OpenFirewall) {
    Write-Host "Configuring Windows Firewall rule for TCP port 8000..." -ForegroundColor Cyan
    $isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if ($isAdmin) {
        if (-not (Get-NetFirewallRule -DisplayName "ProjetoGrupo-API-8000" -ErrorAction SilentlyContinue)) {
            New-NetFirewallRule -DisplayName "ProjetoGrupo-API-8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow | Out-Null
        }
    } else {
        Write-Warning "-OpenFirewall requires Administrator privileges. Skipping firewall rule."
    }
}

if ($SkipStart) {
    Write-Host "Setup complete (-SkipStart). Run: docker compose up --build -d" -ForegroundColor Green
    exit 0
}

Write-Host "[5/5] Building and starting Docker Compose stack..." -ForegroundColor Cyan
docker compose up --build -d
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Stack started! Verify health with:" -ForegroundColor Green
Write-Host "  curl.exe http://localhost:8000/health"
Write-Host "  curl.exe http://localhost:8000/ocr/health"
