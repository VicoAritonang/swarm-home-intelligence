<#
.SYNOPSIS
  Zip the project + offline bundle for transfer, leaving out .venv and caches.

.DESCRIPTION
  The .venv is machine-specific (absolute paths) and is rebuilt by INSTALL.cmd from
  offline\wheels, so it is excluded; so are tool caches and partial downloads. Uses the
  built-in tar.exe (libarchive), which writes Zip64 for archives > 4 GB.

  On the target PC, extract to a SHORT path (Windows 260-char path limit), e.g.:
    tar -xf homeswarm-offline.zip -C C:\
  then run C:\decentralized-ml\INSTALL.cmd.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\pack.ps1
.EXAMPLE
  ... pack.ps1 -Out D:\transfer\homeswarm-offline.zip -Store    # no compression (faster)
#>
param(
    [string]$Out = '',
    [switch]$Store
)
. (Join-Path $PSScriptRoot 'common.ps1')

if (-not (Test-Path (Join-Path $Offline 'SHA256SUMS.txt'))) {
    throw 'offline\ bundle incomplete - run scripts\windows\prepare-offline.ps1 first.'
}
$parent = Split-Path $Root
$name = Split-Path $Root -Leaf
if (-not $Out) { $Out = Join-Path $parent 'homeswarm-offline.zip' }
if (Test-Path $Out) { Remove-Item $Out -Force }

$exclude = @('.venv', '__pycache__', '.mypy_cache', '.ruff_cache', '.pytest_cache', '.hypothesis', '_tmp', '*.part', '*.pyc')
$a = @('-a', '-c', '-f', $Out)
foreach ($e in $exclude) { $a += "--exclude=$e" }
if ($Store) { $a += @('--options', 'zip:compression=store') }
$a += @('-C', $parent, $name)

Write-Step "Packing $Root -> $Out"
$t0 = Get-Date
Invoke-Native -Exe 'tar.exe' -ArgList $a | Out-Null
$zip = Get-Item $Out
Write-Ok ("{0:N2} GB in {1:N0} s" -f ($zip.Length / 1GB), ((Get-Date) - $t0).TotalSeconds)

# sanity: the archive must contain the bundle and no virtualenv
$listing = & tar.exe -tf $Out
if ($listing -match "^$name/\.venv/") { throw '.venv ended up in the archive' }
foreach ($must in @('INSTALL.cmd', 'hs.ps1', 'offline/SHA256SUMS.txt', 'offline/tools/uv.exe')) {
    if (-not ($listing -contains "$name/$must")) { throw "archive is missing $must" }
}
Write-Ok "$($listing.Count) entries; contains INSTALL.cmd + offline bundle, no .venv"
Write-Host ''
Write-Host "Copy $Out to the home PC, extract to a short path (e.g. tar -xf homeswarm-offline.zip -C C:\), run INSTALL.cmd." -ForegroundColor Green
