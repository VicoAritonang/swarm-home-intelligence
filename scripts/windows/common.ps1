# Shared helpers for the HomeSwarm Windows scripts.
# Windows PowerShell 5.1 compatible and ASCII only (PS 5.1 reads BOM-less files as ANSI).

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is 10x slower with the progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Offline = Join-Path $Root 'offline'
$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'        # scripts rewrite files; cp1252 corrupted them before (docs/17)
$env:PYTHONIOENCODING = 'utf-8'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }   # decode tool output (piped) as UTF-8

function Write-Step([string]$Msg) { Write-Host "==> $Msg" -ForegroundColor Cyan }
function Write-Ok([string]$Msg) { Write-Host "    [ok] $Msg" -ForegroundColor Green }
function Write-Note([string]$Msg) { Write-Host "    [!] $Msg" -ForegroundColor Yellow }

# Run a native executable, fail on non-zero exit code. stderr is not turned into PS errors.
function Invoke-Native {
    param([Parameter(Mandatory)][string]$Exe, [string[]]$ArgList = @(), [switch]$AllowFail)
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    # Out-Host: show the tool's output without it becoming this function's return value
    try { & $Exe @ArgList | Out-Host; $code = $LASTEXITCODE } finally { $ErrorActionPreference = $old }
    if ($code -ne 0 -and -not $AllowFail) { throw "'$Exe $($ArgList -join ' ')' exited with code $code" }
    return $code
}

function Test-Command([string]$Name) { return [bool](Get-Command $Name -ErrorAction SilentlyContinue) }

function Get-Uv([switch]$Install) {
    $bundled = Join-Path $Offline 'tools\uv.exe'
    if (Test-Path $bundled) { return $bundled }
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $userUv = Join-Path $env:USERPROFILE '.local\bin\uv.exe'
    if (Test-Path $userUv) { return $userUv }
    if ($Install) {
        # online install (fresh git clone): official standalone installer -> %USERPROFILE%\.local\bin
        Write-Host '    installing uv from https://astral.sh/uv'
        Invoke-Native -Exe 'powershell.exe' -ArgList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command',
            'irm https://astral.sh/uv/install.ps1 | iex') | Out-Null
        if (Test-Path $userUv) { return $userUv }
    }
    throw "uv not found (expected $bundled). Run scripts\windows\prepare-offline.ps1 on a machine with internet first."
}

function Get-Python {
    if (-not (Test-Path $VenvPy)) { throw ".venv missing - run .\INSTALL.cmd (or .\hs.ps1 setup) first." }
    return $VenvPy
}

function Test-DockerUp {
    if (-not (Test-Command 'docker')) { return $false }
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & docker info --format '{{.ServerVersion}}' *> $null
    $ErrorActionPreference = $old
    return ($LASTEXITCODE -eq 0)
}

function Test-DockerImage([string]$Tag) {
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & docker image inspect $Tag *> $null
    $ErrorActionPreference = $old
    return ($LASTEXITCODE -eq 0)
}

function Get-FileUrl([string]$Path) { return 'file:///' + ((Resolve-Path $Path).Path -replace '\\', '/') }
