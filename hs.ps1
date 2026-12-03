<#
.SYNOPSIS
  HomeSwarm command runner for Windows - the PowerShell counterpart of the Makefile.

.DESCRIPTION
  .\hs.ps1 <command> [options] [extra args passed to the underlying script]
  Run ".\hs.ps1 help" for the command list. Works offline after INSTALL.cmd.

.EXAMPLE
  .\hs.ps1 sandbox-up -Speed 30 -Ckpt reports/raw/train/mappo_s0/checkpoint.npz
.EXAMPLE
  .\hs.ps1 train agent=mappo seed=0 budget.total_agent_steps=24000000
.EXAMPLE
  .\hs.ps1 chaos kill peer_a
#>
param(
    [Parameter(Position = 0)][string]$Command = 'help',
    [double]$Speed = 30,
    [string]$Policy = 'auto',
    [string]$Ckpt = '',
    [string]$Scenario = '',
    [switch]$NoBuild,
    [long]$Steps = 8000000,
    [int]$Jobs = 3,
    [string]$Model = '',
    [int]$Port = 8081,
    [switch]$Slow,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest = @()
)
. (Join-Path $PSScriptRoot 'scripts\windows\common.ps1')
Set-Location $Root
$env:JAX_PLATFORMS = 'cpu'     # no JAX GPU backend for Radeon on Windows/WSL (docs/18)
$cl = Join-Path $Root 'data\raw\citylearn'
if (Test-Path (Join-Path $cl 'VERSION')) {
    $clData = Join-Path $cl ("CityLearn-{0}\data" -f (Get-Content (Join-Path $cl 'VERSION')).Trim())
    $env:CITYLEARN_OFFLINE = '1'
    $env:CITYLEARN_LOCAL_DATASETS_PATH = Join-Path $clData 'datasets'
    $env:CITYLEARN_LOCAL_MISC_PATH = Join-Path $clData 'misc'
}
$ddBin = Join-Path $env:ProgramFiles 'Docker\Docker\resources\bin'
if ((Test-Path $ddBin) -and ($env:Path -notlike "*$ddBin*")) { $env:Path = "$ddBin;$env:Path" }
$Compose = 'deploy/compose/sandbox.yml'

function Py([string[]]$ArgList) { Invoke-Native -Exe (Get-Python) -ArgList $ArgList | Out-Null }

function Assert-Docker {
    if (-not (Test-DockerUp)) { throw 'Docker is not running - start Docker Desktop and wait until it says "Engine running".' }
}

function Invoke-E1 {
    # = scripts/run_e1.sh: variants in parallel, seeds sequential, then the E1 evaluation
    $py = Get-Python
    New-Item -ItemType Directory -Force 'reports/raw' | Out-Null
    $variants = @('mappo', 'ippo', 'central')
    $running = @()
    foreach ($v in $variants) {
        while (@($running | Where-Object { $_.State -eq 'Running' }).Count -ge $Jobs) { Start-Sleep -Seconds 10 }
        Write-Host "    start $v (seeds 0,1) -> reports\raw\train_${v}_s*.log"
        $running += Start-Job -Name "e1-$v" -ArgumentList $Root, $py, $v, $Steps -ScriptBlock {
            param($root, $py, $v, $steps)
            Set-Location $root
            $env:PYTHONUTF8 = '1'; $env:JAX_PLATFORMS = 'cpu'
            foreach ($s in 0, 1) {
                $log = "reports\raw\train_${v}_s$s.log"
                & cmd.exe /s /c "`"`"$py`" scripts\train.py agent=$v seed=$s budget.total_agent_steps=$steps > `"$log`" 2>&1`""
                if ($LASTEXITCODE -ne 0) { throw "train $v seed $s failed (see $log)" }
            }
        }
    }
    $running | Wait-Job | Out-Null
    $failed = @($running | Where-Object { $_.State -ne 'Completed' })
    $running | Receive-Job -ErrorAction Continue
    $running | Remove-Job
    if ($failed.Count) { throw "E1 training failed: $($failed.Name -join ', ')" }
    Write-Ok 'E1 training done'
    $ck = @()
    foreach ($v in $variants) { foreach ($s in 0, 1) { $ck += "ckpt:reports/raw/train/${v}_s$s/checkpoint.npz" } }
    Py (@('scripts/run_eval.py', '--eid', 'e1', '--policies', 'rbc_ha') + $ck)
}

function Invoke-SandboxUp {
    Assert-Docker
    $py = Get-Python
    Py @('scripts/sandbox/gen_compose.py', '--speed', "$Speed", '--policy', $Policy, '--scenario', $Scenario)
    if ($Ckpt) { Py @('scripts/sandbox/publish_policy.py', '--ckpt', $Ckpt, '--version', (Get-Date -Format 'yyyyMMdd.HHmmss')) }
    New-Item -ItemType Directory -Force 'deploy/compose/.sandbox/models', 'deploy/compose/.sandbox/keys/trusted' | Out-Null
    if (-not $NoBuild) {
        foreach ($n in @('runtime', 'sim')) {
            $a = @('build', '-q', '-f', "deploy/docker/$n.Dockerfile", '-t', "homeswarm-$n`:latest")
            # offline: reuse the bundled deps image, only the code layer is rebuilt
            if (Test-DockerImage "homeswarm-$n-deps:latest") { $a += @('--build-arg', "BASE=homeswarm-$n-deps:latest") }
            $code = Invoke-Native -Exe 'docker' -ArgList ($a + @('.')) -AllowFail
            if ($code -ne 0) {
                if (Test-DockerImage "homeswarm-$n`:latest") { Write-Note "build of homeswarm-$n failed - using the existing image" }
                else { throw "cannot build homeswarm-$n (run .\hs.ps1 docker-load first)" }
            }
        }
    }
    Invoke-Native -Exe 'docker' -ArgList @('compose', '-f', $Compose, 'up', '-d') | Out-Null
    Write-Ok 'dashboard: http://localhost:8080   (stop: .\hs.ps1 sandbox-down)'
}

function Invoke-Llm {
    $server = Get-ChildItem (Join-Path $Offline 'roadmap\llm\llama.cpp') -Recurse -Filter 'llama-server.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $server) { throw 'llama.cpp not in the bundle (prepare-offline.ps1 without -SkipRoadmap)' }
    $models = @(Get-ChildItem (Join-Path $Offline 'roadmap\llm\models') -Filter *.gguf -ErrorAction SilentlyContinue)
    if ($Model) { $models = @($models | Where-Object { $_.Name -like "*$Model*" }) }
    if (-not $models.Count) { throw "no GGUF model matching '$Model' in offline\roadmap\llm\models" }
    $m = $models[0]
    Write-Ok "$($m.Name) on Vulkan (RX 6700 XT) -> http://127.0.0.1:$Port  (OpenAI-compatible /v1; Ctrl+C to stop)"
    Invoke-Native -Exe $server.FullName -ArgList (@('-m', $m.FullName, '-ngl', '99', '-c', '8192', '--host', '127.0.0.1', '--port', "$Port") + $Rest) | Out-Null
}

function Show-Status {
    $b = Join-Path $Offline 'BUNDLE.json'
    if (Test-Path $b) { Write-Step 'Bundle'; Get-Content $b }
    Write-Step 'Python'
    if (Test-Path $VenvPy) {
        Py @('-c', "import sys, os, jax, torch; print(sys.version.split()[0], '| jax', jax.__version__, jax.devices(), '| torch', torch.__version__, '| cpus', os.cpu_count())")
    } else { Write-Note '.venv missing -> .\INSTALL.cmd' }
    Write-Step 'Docker'
    if (Test-DockerUp) {
        & docker images --format '{{.Repository}}:{{.Tag}}  {{.Size}}' | Where-Object { $_ -match 'homeswarm|mosquitto' }
        & docker ps --format '{{.Names}}  {{.Status}}' | Where-Object { $_ -match '^hs-' }
    } else { Write-Note 'Docker not running' }
}

switch ($Command) {
    'setup' { & (Join-Path $Root 'scripts\windows\install.ps1') @Rest }
    'status' { Show-Status }
    'test' { if ($Slow) { Py (@('-m', 'pytest', '-q') + $Rest) } else { Py (@('-m', 'pytest', '-q', '-m', 'not slow and not docker') + $Rest) } }
    'lint' { Py @('-m', 'ruff', 'check', 'homeswarm', 'tests', 'scripts', 'dashboard'); Py @('-m', 'mypy', 'homeswarm/core') }
    'data' { Py @('scripts/data/download_others.py'); Py @('scripts/fit_occupants.py') }
    'bench' { Py (@('scripts/benchmark_sim.py') + $Rest) }
    'train' { Py (@('scripts/train.py') + $Rest) }
    'e0' { Py @('scripts/run_eval.py', '--eid', 'e0', '--policies', 'rbc_ha', 'rbc_sched', 'random', 'noop') }
    'e1' { Invoke-E1 }
    'e7' { Py (@('scripts/run_e7.py') + $Rest) }
    'e8' { Py (@('scripts/run_e8.py', '--ckpt', 'reports/raw/train/mappo_s0/checkpoint.npz') + $Rest) }
    'e10' { Py (@('scripts/run_e10.py') + $Rest) }
    'e13' { Py (@('scripts/run_e13.py') + $Rest) }
    'twin' { Py (@('scripts/run_twin_sysid.py') + $Rest) }
    'report' { Py @('scripts/make_report.py') }
    'tower-comfort' { Py (@('scripts/tower/train_comfortnet.py') + $Rest) }
    'tower-train' { Py (@('scripts/tower/train_marl.py') + $Rest) }
    'tower-eval' { Py (@('scripts/tower/run_eval.py') + $Rest) }
    'tower-supervised' {
        Py @('scripts/tower/collect_telemetry.py', '--split', 'train', '--buildings', '32', '--days', '4')
        Py @('scripts/tower/collect_telemetry.py', '--split', 'test_iid', '--buildings', '16', '--days', '4')
        Py @('scripts/tower/train_fdd.py'); Py @('scripts/tower/run_ops_value.py'); Py @('scripts/tower/train_crowdcast.py')
    }
    'tower-robust' { Py (@('scripts/tower/run_robustness.py') + $Rest) }
    'tower-report' { Py @('scripts/tower/make_report.py'); Py @('scripts/tower/export_lab.py') }
    'lab' { Start-Process 'http://localhost:8090'; Py @('-m', 'uvicorn', 'lab.app:app', '--port', '8090') }
    'lab-docker' { Assert-Docker; Invoke-Native -Exe 'docker' -ArgList @('compose', '-f', 'deploy/compose/lab.yml', 'up', '-d') | Out-Null; Start-Process 'http://localhost:8090' }
    'py' { Py $Rest }
    'sandbox-up' { Invoke-SandboxUp }
    'sandbox-down' { Assert-Docker; Invoke-Native -Exe 'docker' -ArgList @('compose', '-f', $Compose, 'down') | Out-Null }
    'sandbox-ps' { Assert-Docker; Invoke-Native -Exe 'docker' -ArgList @('compose', '-f', $Compose, 'ps') | Out-Null }
    'sandbox-logs' { Assert-Docker; Invoke-Native -Exe 'docker' -ArgList (@('compose', '-f', $Compose, 'logs', '--tail', '100') + $Rest) | Out-Null }
    'chaos' { Assert-Docker; if (-not $Rest.Count) { $Rest = @('suite') }; Py (@('scripts/sandbox/chaos.py') + $Rest) }
    'hil-summary' { Py (@('scripts/sandbox/hil_summary.py') + $Rest) }
    'docker-load' { Assert-Docker; Invoke-Native -Exe 'docker' -ArgList @('load', '-i', (Join-Path $Offline 'docker\homeswarm-images.tar')) | Out-Null }
    'dashboard' { Start-Process 'http://localhost:8080' }
    'llm' { Invoke-Llm }
    'energyplus' {
        $ep = Get-ChildItem (Join-Path $Offline 'roadmap\energyplus') -Recurse -Filter 'energyplus.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $ep) { throw 'EnergyPlus not unpacked - run .\hs.ps1 setup -WithExtras' }
        Invoke-Native -Exe $ep.FullName -ArgList (@('--version') + $Rest) | Out-Null
    }
    default {
        @'
HomeSwarm - .\hs.ps1 <command>        (Makefile counterpart; works offline)

 setup [-WithExtras]   install from offline\ (same as INSTALL.cmd)
 status                bundle, Python/JAX/torch, Docker images and containers
 test [-Slow]          pytest (default skips slow + docker tests)      lint   ruff + mypy core/
 data                  re-check data\raw + refit occupant model (offline)
 bench [args]          sim throughput                                   e0     non-RL baselines
 train <hydra args>    e.g. train agent=mappo seed=0 budget.total_agent_steps=24000000
 e1 [-Steps 8000000] [-Jobs 3]   MAPPO/IPPO/central x 2 seeds, then evaluation
 e7 | e8 | e10 | e13 | twin      other experiments (extra args passed through)
 report                rebuild reports\RESULTS.md

 TowerSwarm (gedung apartemen, docs/20-23):
 tower-comfort         ComfortNet dari ASHRAE DB II (ET1)
 tower-train [--variant mfmappo|ippo --seed 0 --steps 40e6]   MARL swarm (ET2)
 tower-eval [--eid et2 --policies bms_schedule smart_rbc ckpt:...]
 tower-supervised      telemetri -> FDD (ET3) -> nilai ops (ET4) -> CrowdCast (ET5)
 tower-robust          ET6 ketahanan + ET7 atribusi tuas
 tower-report          reports\TOWER_RESULTS.md + data lab
 lab | lab-docker      TowerSwarm Lab di http://localhost:8090
 py <args>             run the .venv Python (CityLearn offline env vars set)

 sandbox-up [-Speed 30] [-Policy auto|rbc] [-Ckpt path] [-Scenario sc01] [-NoBuild]
 sandbox-down | sandbox-ps | sandbox-logs [service] | dashboard | hil-summary
 chaos [suite | kill peer_a | ...]                                 docker-load

 llm [-Model qwen] [-Port 8081]   llama.cpp server on the GPU (Vulkan) for the M11 goal translator
 energyplus            EnergyPlus version check (after setup -WithExtras)
'@ | Write-Host
    }
}
