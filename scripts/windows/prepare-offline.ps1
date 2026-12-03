<#
.SYNOPSIS
  Download everything HomeSwarm needs into .\offline (run this on a machine WITH internet).

.DESCRIPTION
  Produces a self-contained bundle so the project can be zipped (scripts\windows\pack.ps1),
  moved to an offline Windows PC and installed with INSTALL.cmd:

    offline\tools\uv.exe                     uv (Python + package manager)
    offline\python\<tag>\cpython-*.tar.gz    CPython 3.12 build, served to uv as a file:// mirror
    offline\wheels\*.whl                     every wheel for win_amd64 / cp312 (torch CPU)
    offline\requirements*.txt                exact pins (frozen from the working .venv)
    offline\docker\homeswarm-images.tar      sandbox images (+ "-deps" bases for offline rebuilds)
    offline\installers\                      Docker Desktop, WSL, VC++ runtime
    offline\roadmap\                         EnergyPlus, llama.cpp (Vulkan) + GGUF models
    data\raw\{epw,esc50,citylearn}\          roadmap datasets (docs/13)
    offline\SHA256SUMS.txt                   checked by install.ps1

  Files are fetched in parallel (servers throttle per connection), partial downloads resume,
  wheels are checked against the index sha256. Re-runnable: finished files are skipped.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\prepare-offline.ps1
.EXAMPLE
  ... prepare-offline.ps1 -SkipRoadmap                       # only what the current code needs
.EXAMPLE
  ... prepare-offline.ps1 -LlmModels qwen3.5-2b,qwen3.5-4b,gemma-4-e2b -Parallel 10
#>
param(
    [switch]$SkipDocker,
    [switch]$SkipInstallers,
    [switch]$SkipRoadmap,
    [string[]]$LlmModels = @('qwen3.5-2b', 'gemma-4-e2b'),
    [string]$PythonVersion = '3.12',
    [int]$Parallel = 8
)
. (Join-Path $PSScriptRoot 'common.ps1')

$TorchIndex = 'https://download.pytorch.org/whl/cpu'
# M11 goal translator candidates (docs/11: 1-3B instruct, Indonesian, Q4 GGUF; compare 2-3).
$LlmCatalog = @{
    'qwen3.5-2b'  = 'unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf'
    'qwen3.5-4b'  = 'unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf'
    'gemma-4-e2b' = 'unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf'
}
# EPW TMYx (climate.onebuilding.org) for the sim's weather cities (docs/13 sec 1.3, L2 EnergyPlus).
$EpwBase = 'https://climate.onebuilding.org/WMO_Region_5_Southwest_Pacific/IDN_Indonesia/JW_Jawa/'
$EpwFiles = @(
    'IDN_JW_Jakarta-Soekarno-Hatta.Intl.AP.967490_TMYx.2011-2025.zip',
    'IDN_JW_Surabaya-Juanda.Intl.AP.969350_TMYx.2011-2025.zip',
    'IDN_JW_Bandung-Sastranegara.Intl.AP.967810_TMYx.2011-2025.zip',
    'IDN_JW_Denpasar-Ngurah.Rai.Intl.AP.972300_TMYx.2011-2025.zip'
)
# Roadmap packages (installed at home with: INSTALL.cmd -WithExtras): CityLearn (E14b),
# DEHB (HPO, docs/16 sec 4), ONNX export path for TinyML (E13).
$ExtraPackages = @('citylearn', 'dehb', 'onnx', 'onnxscript', 'onnxruntime')

$Tmp = Join-Path $Offline '_tmp'
New-Item -ItemType Directory -Force $Offline, $Tmp | Out-Null
$Bundle = [ordered]@{ created = (Get-Date -Format 'yyyy-MM-dd HH:mm'); host = $env:COMPUTERNAME }

function New-Download([string]$Url, [string]$Dest, [string]$Sha256 = '') {
    return @{ Url = $Url; Dest = $Dest; Sha256 = $Sha256; Tries = 0; Proc = $null }
}

# Parallel curl downloader: per-connection throughput is the bottleneck on throttled links.
function Get-Files([object[]]$Items, [int]$MaxParallel = $Parallel) {
    $queue = New-Object System.Collections.Queue
    $cached = 0
    foreach ($i in $Items) {
        if (Test-Path $i.Dest) { $cached++; continue }
        New-Item -ItemType Directory -Force (Split-Path $i.Dest) | Out-Null
        $queue.Enqueue($i)
    }
    Write-Host ("    {0} files to fetch, {1} already present, {2} parallel connections" -f $queue.Count, $cached, $MaxParallel)
    $active = New-Object System.Collections.ArrayList
    $lastReport = Get-Date
    while ($queue.Count -or $active.Count) {
        while ($queue.Count -and $active.Count -lt $MaxParallel) {
            $i = $queue.Dequeue(); $i.Tries++
            $argStr = '-sS -L --fail --retry 8 --retry-delay 5 --retry-all-errors --connect-timeout 30 -C - -o "{0}.part" "{1}"' -f $i.Dest, $i.Url
            $i.Proc = Start-Process -FilePath 'curl.exe' -ArgumentList $argStr -NoNewWindow -PassThru
            $null = $i.Proc.Handle      # needed so ExitCode is available after exit (PS quirk)
            [void]$active.Add($i)
        }
        Start-Sleep -Milliseconds 500
        foreach ($i in @($active)) {
            if (-not $i.Proc.HasExited) { continue }
            $active.Remove($i)
            $part = "$($i.Dest).part"
            $ok = ($i.Proc.ExitCode -eq 0) -and (Test-Path $part)
            if ($ok -and $i.Sha256 -and (Get-FileHash $part -Algorithm SHA256).Hash.ToLower() -ne $i.Sha256) {
                Remove-Item $part; $ok = $false; Write-Note "sha256 mismatch: $(Split-Path $i.Dest -Leaf)"
            }
            if ($ok) { Move-Item $part $i.Dest -Force; Write-Ok ("{0} ({1:N1} MB)" -f (Split-Path $i.Dest -Leaf), ((Get-Item $i.Dest).Length / 1MB)) }
            elseif ($i.Tries -lt 4) { Write-Note "retrying $(Split-Path $i.Dest -Leaf) (curl exit $($i.Proc.ExitCode))"; $queue.Enqueue($i) }
            else { throw "download failed after $($i.Tries) attempts: $($i.Url)" }
        }
        if (((Get-Date) - $lastReport).TotalSeconds -ge 60 -and $active.Count) {
            $mb = ($active | ForEach-Object { $p = "$($_.Dest).part"; if (Test-Path $p) { (Get-Item $p).Length } else { 0 } } | Measure-Object -Sum).Sum / 1MB
            Write-Host ("    ... {0} active ({1:N0} MB so far), {2} queued: {3}" -f $active.Count, $mb, $queue.Count,
                (($active | ForEach-Object { Split-Path $_.Dest -Leaf } | Select-Object -First 3) -join ', '))
            $lastReport = Get-Date
        }
    }
}

function Get-GitHubAsset([string]$Repo, [string]$Pattern, [switch]$AllowPrerelease) {
    $headers = @{ 'User-Agent' = 'homeswarm-offline' }
    if ($env:GITHUB_TOKEN) { $headers['Authorization'] = "Bearer $env:GITHUB_TOKEN" }
    # scan recent releases: llama.cpp publishes its b<N> binary builds only as prereleases
    $rels = Invoke-RestMethod "https://api.github.com/repos/$Repo/releases?per_page=15" -Headers $headers
    foreach ($r in $rels) {
        if ($r.draft -or ($r.prerelease -and -not $AllowPrerelease)) { continue }
        $a = $r.assets | Where-Object { $_.name -match $Pattern } | Select-Object -First 1
        if ($a) { return [pscustomobject]@{ Tag = $r.tag_name; Name = $a.name; Url = $a.browser_download_url } }
    }
    throw "no release asset matching '$Pattern' in $Repo"
}

# --------------------------------------------------------------------------------------------
Write-Step 'uv'
$uv = Join-Path $Offline 'tools\uv.exe'
if (-not (Test-Path $uv)) {
    $a = Get-GitHubAsset 'astral-sh/uv' '^uv-x86_64-pc-windows-msvc\.zip$'
    $zip = Join-Path $Tmp $a.Name
    Get-Files @(New-Download $a.Url $zip)
    $x = Join-Path $Tmp 'uv'
    Expand-Archive $zip $x -Force
    New-Item -ItemType Directory -Force (Split-Path $uv) | Out-Null
    Get-ChildItem $x -Recurse -Filter 'uv*.exe' | Copy-Item -Destination (Split-Path $uv) -Force
}
$Bundle.uv = (& $uv --version)
Write-Ok $Bundle.uv

# --------------------------------------------------------------------------------------------
Write-Step "Python $PythonVersion (python-build-standalone, for uv --mirror file://)"
$probe = Join-Path $Tmp 'py-probe'
New-Item -ItemType Directory -Force $probe | Out-Null
$env:UV_PYTHON_INSTALL_DIR = $probe       # empty dir -> uv prints download URLs, not local installs
$listing = & $uv python list $PythonVersion --show-urls --python-preference only-managed
Remove-Item Env:\UV_PYTHON_INSTALL_DIR
$rx = '^cpython-(3\.\d+\.\d+)-windows-x86_64-none\s+(https://\S+)'
$line = $listing | Where-Object { $_ -match $rx } | Select-Object -First 1
if (-not $line) { throw "uv did not list a CPython $PythonVersion download:`n$listing" }
$null = $line -match $rx
$pyVer = $Matches[1]; $pyUrl = $Matches[2]
$rel = ($pyUrl -split '/releases/download/')[1]            # <tag>/<file, url-encoded>
$pyDest = Join-Path $Offline ('python\' + [uri]::UnescapeDataString($rel).Replace('/', '\'))
Get-ChildItem (Join-Path $Offline 'python') -Recurse -Filter 'cpython-*.tar.gz' -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -ne $pyDest } | ForEach-Object { Remove-Item $_.Directory -Recurse -Force }
Get-Files @(New-Download $pyUrl $pyDest)
Set-Content -Path (Join-Path $Offline 'python\VERSION') -Value $pyVer -Encoding ascii
$Bundle.python = $pyVer
Write-Ok "CPython $pyVer"

# --------------------------------------------------------------------------------------------
Write-Step 'Python package locks'
$lock = Join-Path $Offline 'requirements.lock.txt'
$extraLock = Join-Path $Offline 'requirements.extra.lock.txt'
$wheels = Join-Path $Offline 'wheels'
New-Item -ItemType Directory -Force $wheels | Out-Null
$header = '# HomeSwarm exact pins for Windows x64 / CPython 3.12 - generated by scripts/windows/prepare-offline.ps1'
if (Test-Path $VenvPy) {
    # the .venv that produced reports/RESULTS.md is the known-good set
    $pins = & $uv pip freeze --python $VenvPy | Where-Object { $_ -and $_ -notmatch '^-e ' -and $_ -notmatch ' @ file:' }
    Set-Content -Path $lock -Value (@($header, '# source: uv pip freeze of the working .venv') + $pins) -Encoding ascii
} else {
    Invoke-Native -Exe $uv -ArgList @('pip', 'compile', (Join-Path $Root 'pyproject.toml'), '--extra', 'sim', '--extra', 'runtime',
        '--extra', 'dev', '--extra', 'perception', '--python-version', $PythonVersion, '--python-platform', 'x86_64-pc-windows-msvc',
        '--extra-index-url', $TorchIndex, '--index-strategy', 'unsafe-best-match', '--no-header', '-q', '-o', $lock) | Out-Null
}
Write-Ok "$(@(Get-Content $lock | Where-Object { $_ -notmatch '^#' }).Count) pinned packages -> requirements.lock.txt"
if (-not $SkipRoadmap) {
    $extraIn = Join-Path $Tmp 'requirements.extra.in'
    Set-Content -Path $extraIn -Value $ExtraPackages -Encoding ascii
    $code = Invoke-Native -Exe $uv -ArgList @('pip', 'compile', $extraIn, '-c', $lock, '--python-version', $PythonVersion,
        '--python-platform', 'x86_64-pc-windows-msvc', '--extra-index-url', $TorchIndex, '--index-strategy', 'unsafe-best-match',
        '--no-header', '-q', '-o', $extraLock) -AllowFail
    if ($code -ne 0) { Write-Note 'roadmap packages did not resolve against the lock - skipped'; Remove-Item $extraLock -ErrorAction SilentlyContinue }
    else { Write-Ok "roadmap packages ($($ExtraPackages -join ', ')) -> requirements.extra.lock.txt" }
}
# same pins for the online install of a git clone (install.ps1 without offline\)
$gitReqs = Join-Path $Root 'requirements'
Set-Content -Path (Join-Path $gitReqs 'win-cpu.lock.txt') -Value (@($header, '# online install of a git clone (INSTALL.cmd without offline\)') +
    @(Get-Content $lock | Where-Object { $_ -notmatch '^#' })) -Encoding ascii
if (Test-Path $extraLock) { Copy-Item $extraLock (Join-Path $gitReqs 'win-cpu-extra.lock.txt') -Force }
Set-Content -Path (Join-Path $gitReqs 'python-version.txt') -Value ($pyVer -replace '^(\d+\.\d+).*', '$1') -Encoding ascii   # minor only: older uv lacks new patch builds

# Resolve every pin to its exact file URL + sha256 (pip --dry-run --report reads only metadata),
# then download the files in parallel below.
$buildReq = Join-Path $Tmp 'requirements.build.txt'
Set-Content -Path $buildReq -Value @('hatchling', 'trove-classifiers') -Encoding ascii   # backend for `pip install -e .`
$report = Join-Path $Tmp 'pip-report.json'
$pipArgs = @('tool', 'run', '--python', $PythonVersion, '--from', 'pip', 'pip', 'install', '--dry-run', '--ignore-installed',
    '--no-deps', '--prefer-binary', '--disable-pip-version-check', '-q', '--report', $report, '--extra-index-url', $TorchIndex,
    '-r', $lock, '-r', $buildReq)
if (Test-Path $extraLock) { $pipArgs += @('-r', $extraLock) }
Invoke-Native -Exe $uv -ArgList $pipArgs | Out-Null
# parsed in Python: the report embeds package READMEs and exceeds PS 5.1 ConvertFrom-Json's 2 MB limit
$py = "import json,sys`nfor it in json.load(open(sys.argv[1],encoding='utf-8'))['install']:`n d=it['download_info']; print(d['url'], d.get('archive_info',{}).get('hashes',{}).get('sha256',''), it['metadata']['name']+'=='+it['metadata']['version'], sep='\t')"
$rows = & $uv run --no-project --python $PythonVersion -- python -I -c $py $report
if ($LASTEXITCODE -ne 0) { throw 'could not parse the pip report' }
$sdists = @()
$downloads = @()
foreach ($row in $rows) {
    $url, $sha, $pin = $row -split "`t"
    $file = [uri]::UnescapeDataString(($url -split '[?#]')[0].Split('/')[-1])
    if ($file -like '*.whl') { $downloads += New-Download $url (Join-Path $wheels $file) $sha }
    else { $sdists += $pin }
}
Write-Ok "$($downloads.Count) wheels resolved; sdist-only (built locally): $($sdists -join ', ')"

# --------------------------------------------------------------------------------------------
$dockerJob = $null
if (-not $SkipDocker) {
    Write-Step 'Docker images: build in the background while files download'
    if (-not (Test-DockerUp)) { throw 'Docker is not running. Start Docker Desktop or pass -SkipDocker.' }
    $tar = Join-Path $Offline 'docker\homeswarm-images.tar'
    New-Item -ItemType Directory -Force (Split-Path $tar) | Out-Null
    $images = @('homeswarm-runtime-deps:latest', 'homeswarm-runtime:latest', 'homeswarm-sim-deps:latest',
        'homeswarm-sim:latest', 'homeswarm-lab:latest', 'eclipse-mosquitto:2', 'python:3.12-slim')
    $Bundle.docker_images = $images
    $dockerLog = Join-Path $Tmp 'docker.log'
    $dockerJob = Start-Job -ArgumentList $Root, $tar, $images, $dockerLog -ScriptBlock {
        param($root, $tar, $images, $log)
        $ErrorActionPreference = 'Continue'
        function Run([string[]]$a) {
            & docker @a *>> $log
            if ($LASTEXITCODE -ne 0) { throw "docker $($a -join ' ') failed (exit $LASTEXITCODE), see $log" }
        }
        foreach ($n in @('runtime', 'sim')) {
            $df = Join-Path $root "deploy\docker\$n.Dockerfile"
            Run @('build', '--pull', '--progress', 'plain', '-f', $df, '--target', 'deps', '-t', "homeswarm-$n-deps:latest", $root)
            Run @('build', '--progress', 'plain', '-f', $df, '--build-arg', "BASE=homeswarm-$n-deps:latest", '-t', "homeswarm-$n`:latest", $root)
        }
        # TowerSwarm Lab (web UI + experiment runner, docs/24)
        Run @('build', '--progress', 'plain', '-f', (Join-Path $root 'deploy\docker\lab.Dockerfile'), '-t', 'homeswarm-lab:latest', $root)
        Run @('pull', 'eclipse-mosquitto:2')
        if (Test-Path $tar) { Remove-Item $tar }
        Run (@('save', '-o', $tar) + $images)
    }
}

# --------------------------------------------------------------------------------------------
if (-not $SkipInstallers) {
    $inst = Join-Path $Offline 'installers'
    $downloads += New-Download 'https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe' (Join-Path $inst 'DockerDesktopInstaller.exe')
    $wsl = Get-GitHubAsset 'microsoft/WSL' '^wsl\.[\d.]+\.x64\.msi$'
    Get-ChildItem $inst -Filter 'wsl.*.x64.msi' -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne $wsl.Name } | Remove-Item
    $downloads += New-Download $wsl.Url (Join-Path $inst $wsl.Name)
    $downloads += New-Download 'https://aka.ms/vs/17/release/vc_redist.x64.exe' (Join-Path $inst 'vc_redist.x64.exe')
    $Bundle.wsl = $wsl.Tag
}
if (-not $SkipRoadmap) {
    $epwDir = Join-Path $Root 'data\raw\epw'
    foreach ($f in $EpwFiles) { $downloads += New-Download ($EpwBase + $f) (Join-Path $epwDir $f) }
    $ep = Get-GitHubAsset 'NREL/EnergyPlus' '^EnergyPlus-[\d.]+-\w+-Windows-x86_64\.zip$'
    $downloads += New-Download $ep.Url (Join-Path $Offline "roadmap\energyplus\$($ep.Name)")
    $Bundle.energyplus = $ep.Tag
    $ll = Get-GitHubAsset 'ggml-org/llama.cpp' '^llama-b\d+-bin-win-vulkan-x64\.zip$' -AllowPrerelease
    $llZip = Join-Path $Offline "roadmap\llm\$($ll.Name)"
    $downloads += New-Download $ll.Url $llZip
    $Bundle.llama_cpp = $ll.Tag
    $Bundle.llm_models = @()
    foreach ($m in $LlmModels) {
        if (-not $LlmCatalog.ContainsKey($m)) { throw "unknown LLM '$m' (known: $($LlmCatalog.Keys -join ', '))" }
        $parts = $LlmCatalog[$m] -split '/'
        $repo = $parts[0] + '/' + $parts[1]; $file = $parts[2]
        $downloads += New-Download "https://huggingface.co/$repo/resolve/main/$file" (Join-Path $Offline "roadmap\llm\models\$file")
        $Bundle.llm_models += "$repo/$file"
    }
    $downloads += New-Download 'https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip' (Join-Path $Root 'data\raw\esc50\ESC-50-master.zip')
    $cl = ''
    if (Test-Path $extraLock) { $cl = (Get-Content $extraLock | Where-Object { $_ -match '^citylearn==' }) -replace '^citylearn==', '' }
    if ($cl) {
        $clDir = Join-Path $Root 'data\raw\citylearn'
        $downloads += New-Download "https://codeload.github.com/citylearn-project/CityLearn/zip/refs/tags/v$cl" (Join-Path $clDir "CityLearn-$cl.zip")
        $Bundle.citylearn = $cl
    }
}

Write-Step 'Downloading (wheels, installers, roadmap resources)'
# biggest first so the long transfers overlap with the many small ones
Get-Files @($downloads | Sort-Object { $_.Sha256 -eq '' } -Descending)

if ($sdists.Count) {
    Write-Step "Building wheels for sdist-only pins: $($sdists -join ', ')"
    Invoke-Native -Exe $uv -ArgList (@('tool', 'run', '--python', $PythonVersion, '--from', 'pip', 'pip', 'wheel', '--no-deps',
        '--disable-pip-version-check', '-q', '--wheel-dir', $wheels) + $sdists) | Out-Null
}
$Bundle.wheels = @(Get-ChildItem $wheels -Filter *.whl).Count
Write-Ok "$($Bundle.wheels) wheels in offline\wheels"

if (-not $SkipRoadmap) {
    Write-Step 'Unpacking roadmap resources'
    foreach ($f in $EpwFiles) {
        $d = Join-Path $epwDir ([IO.Path]::GetFileNameWithoutExtension($f))
        if (-not (Test-Path $d)) { Expand-Archive (Join-Path $epwDir $f) $d -Force }
    }
    $llDir = Join-Path $Offline 'roadmap\llm\llama.cpp'
    $stamp = Join-Path $llDir 'BUILD'
    if (-not ((Test-Path $stamp) -and (Get-Content $stamp) -eq $ll.Tag)) {
        if (Test-Path $llDir) { Remove-Item $llDir -Recurse -Force }
        Expand-Archive $llZip $llDir -Force
        Set-Content $stamp $ll.Tag -Encoding ascii
    }
    Get-ChildItem (Join-Path $Offline 'roadmap\llm') -Filter 'llama-b*-bin-win-vulkan-x64.zip' | Where-Object { $_.Name -ne $ll.Name } | Remove-Item
    if ($cl -and -not (Test-Path (Join-Path $clDir "CityLearn-$cl\data\datasets"))) {
        Invoke-Native -Exe 'tar.exe' -ArgList @('-xf', (Join-Path $clDir "CityLearn-$cl.zip"), '-C', $clDir, "CityLearn-$cl/data") | Out-Null
    }
    if ($cl) { Set-Content -Path (Join-Path $clDir 'VERSION') -Value $cl -Encoding ascii }
    Write-Ok 'EPW, llama.cpp, CityLearn data unpacked'
}

if ($dockerJob) {
    Write-Step 'Waiting for the Docker image build/save'
    $dockerJob | Wait-Job | Out-Null
    if ($dockerJob.State -ne 'Completed') {
        Get-Content $dockerLog -Tail 30 | Write-Host
        $dockerJob | Receive-Job -ErrorAction Continue
        throw 'Docker image build failed (log above). Re-run this script; downloads already done are skipped.'
    }
    Remove-Job $dockerJob
    Write-Ok ("homeswarm-images.tar ({0:N0} MB)" -f ((Get-Item $tar).Length / 1MB))
}

# --------------------------------------------------------------------------------------------
Write-Step 'Checksums'
Remove-Item $Tmp -Recurse -Force
$sums = Get-ChildItem $Offline -Recurse -File | Where-Object { $_.Name -notin @('SHA256SUMS.txt', 'BUNDLE.json') -and $_.Name -notlike '*.part' } |
    ForEach-Object { '{0}  {1}' -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.FullName.Substring($Offline.Length + 1) }
Set-Content -Path (Join-Path $Offline 'SHA256SUMS.txt') -Value $sums -Encoding ascii
$Bundle | ConvertTo-Json | Set-Content -Path (Join-Path $Offline 'BUNDLE.json') -Encoding ascii
$size = (Get-ChildItem $Offline -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
Write-Ok ("{0} files, {1:N2} GB in offline\ (+ roadmap datasets in data\raw)" -f $sums.Count, $size)
Write-Host ''
Write-Host 'Next: powershell -ExecutionPolicy Bypass -File scripts\windows\pack.ps1   (zip without .venv/caches)' -ForegroundColor Green
