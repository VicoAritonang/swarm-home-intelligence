<#
.SYNOPSIS
  Install HomeSwarm on a Windows PC, from the .\offline bundle (no internet) or, for a fresh
  git clone without offline\, from the internet using the same pinned versions.

.DESCRIPTION
  Usually started through INSTALL.cmd in the project root. Idempotent: run it again after a
  reboot and it continues where it stopped.

    1. verify the bundle (offline\SHA256SUMS.txt)
    2. prerequisites: VC++ runtime, WSL 2, Docker Desktop (UAC prompts; may ask for a reboot)
    3. CPython 3.12 via uv from the bundled mirror -> .venv
    4. every package from offline\wheels (no package index)
    5. docker load of the sandbox images
    6. smoke test (imports + fast pytest)

  Online mode (no offline\wheels): uv is installed if missing, CPython and the packages in
  requirements\win-cpu.lock.txt are downloaded (torch from the CPU index), the VC++ runtime is
  installed if missing, and WSL/Docker are left alone (only the device sandbox needs them; the
  sandbox images are then built by .\hs.ps1 sandbox-up).

.EXAMPLE
  .\INSTALL.cmd
.EXAMPLE
  .\INSTALL.cmd -WithExtras          # + CityLearn, DEHB, ONNX; unpack EnergyPlus and ESC-50
.EXAMPLE
  .\INSTALL.cmd -SkipPrereqs -SkipVerify -Recreate
#>
param(
    [switch]$WithExtras,
    [switch]$SkipPrereqs,
    [switch]$SkipDocker,
    [switch]$SkipVerify,
    [switch]$SkipTests,
    [switch]$Recreate
)
. (Join-Path $PSScriptRoot 'common.ps1')

$Online = -not (Test-Path (Join-Path $Offline 'wheels'))
$Reqs = Join-Path $Root 'requirements'
$TorchIndex = 'https://download.pytorch.org/whl/cpu'
if ($Online) {
    Write-Step 'No offline\ bundle -> online install (pinned versions from requirements\)'
    $uv = Get-Uv -Install
    $SkipVerify = $true
} else {
    $uv = Get-Uv
    $env:UV_OFFLINE = '1'
}
$env:UV_LINK_MODE = 'copy'
$Inst = Join-Path $Offline 'installers'
$needReboot = $false

function Invoke-Elevated([string]$File, [string[]]$ArgList) {
    Write-Host "    (administrator prompt) $([IO.Path]::GetFileName($File)) $($ArgList -join ' ')"
    $p = Start-Process -FilePath $File -ArgumentList $ArgList -Verb RunAs -Wait -PassThru
    return $p.ExitCode
}

# ---------------------------------------------------------------------------------------------
Write-Step 'Unblock downloaded files (zip "mark of the web") + script execution policy'
Get-ChildItem $Root -Recurse -File -Include *.ps1, *.cmd, *.exe, *.dll, *.msi -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notlike "$Root\.venv\*" } | Unblock-File
$policy = Get-ExecutionPolicy
if ($policy -in @('Restricted', 'AllSigned', 'Undefined')) {
    try {
        Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force
        Write-Ok "execution policy (CurrentUser) $policy -> RemoteSigned, so .\hs.ps1 can run"
    } catch { Write-Note "could not change execution policy; use: powershell -ExecutionPolicy Bypass -File hs.ps1 ..." }
} else { Write-Ok "execution policy: $policy" }

# ---------------------------------------------------------------------------------------------
if (-not $SkipVerify) {
    Write-Step 'Verify bundle checksums'
    $lines = Get-Content (Join-Path $Offline 'SHA256SUMS.txt')
    $bad = @()
    foreach ($l in $lines) {
        $hash, $rel = $l -split '  ', 2
        $f = Join-Path $Offline $rel
        if (-not (Test-Path $f)) { $bad += "missing  $rel"; continue }
        if ((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -ne $hash) { $bad += "corrupt  $rel" }
    }
    if ($bad.Count) { $bad | ForEach-Object { Write-Host "    $_" -ForegroundColor Red }; throw "$($bad.Count) bundle files are missing/corrupt - copy the zip again." }
    Write-Ok "$($lines.Count) files OK"
}

# ---------------------------------------------------------------------------------------------
if (-not $SkipPrereqs) {
    Write-Step 'Prerequisites'
    $vc = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64' -ErrorAction SilentlyContinue
    if ($vc -and $vc.Installed -eq 1) { Write-Ok "VC++ runtime $($vc.Version)" }
    else {
        $vcExe = Join-Path $Inst 'vc_redist.x64.exe'
        if ($Online) {
            $vcExe = Join-Path $env:TEMP 'vc_redist.x64.exe'
            Invoke-WebRequest 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile $vcExe -UseBasicParsing
        }
        $c = Invoke-Elevated $vcExe @('/install', '/quiet', '/norestart')
        if ($c -eq 3010) { $needReboot = $true } elseif ($c -notin @(0, 1638)) { throw "vc_redist failed ($c)" }
        Write-Ok 'VC++ runtime installed'
    }
}
if ($Online -and -not $SkipPrereqs) {
    Write-Note 'online mode: WSL/Docker Desktop not installed here - only the device sandbox needs them (training/Lab do not)'
}
if (-not $SkipPrereqs -and -not $Online) {

    $features = @('Microsoft-Windows-Subsystem-Linux', 'VirtualMachinePlatform')
    $off = $features | Where-Object { (Get-CimInstance Win32_OptionalFeature -Filter "Name='$_'").InstallState -ne 1 }
    if ($off) {
        $cmd = ($off | ForEach-Object { "dism.exe /online /enable-feature /featurename:$_ /all /norestart" }) -join '; '
        Invoke-Elevated 'powershell.exe' @('-NoProfile', '-Command', $cmd) | Out-Null
        $needReboot = $true
        Write-Ok "enabled Windows features: $($off -join ', ') (reboot required)"
    } else { Write-Ok 'Windows features: WSL + VirtualMachinePlatform' }

    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & wsl.exe --version *> $null; $wslCode = $LASTEXITCODE
    $ErrorActionPreference = $old
    if ($wslCode -ne 0) {
        $msi = Get-ChildItem $Inst -Filter 'wsl.*.x64.msi' | Select-Object -First 1
        $c = Invoke-Elevated 'msiexec.exe' @('/i', "`"$($msi.FullName)`"", '/quiet', '/norestart')
        if ($c -eq 3010) { $needReboot = $true } elseif ($c -ne 0) { throw "WSL install failed ($c)" }
        Write-Ok "WSL installed ($($msi.Name))"
    } else { Write-Ok 'WSL present' }

    $dd = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (-not (Test-Path $dd)) {
        $c = Invoke-Elevated (Join-Path $Inst 'DockerDesktopInstaller.exe') @('install', '--quiet', '--accept-license', '--backend=wsl-2')
        if ($c -eq 3010) { $needReboot = $true } elseif ($c -ne 0) { throw "Docker Desktop install failed ($c)" }
        Write-Ok 'Docker Desktop installed'
        $needReboot = $true      # docker-users group membership + WSL kernel only apply after sign-in
    } else { Write-Ok 'Docker Desktop present' }

    if ($needReboot) {
        Write-Host ''
        Write-Host 'Restart Windows, then run INSTALL.cmd again (it continues from here).' -ForegroundColor Yellow
        exit 3010
    }
}

# ---------------------------------------------------------------------------------------------
if ($Online) {
    Write-Step 'Python (download via uv)'
    $pyVer = (Get-Content (Join-Path $Reqs 'python-version.txt')).Trim()
    Invoke-Native -Exe $uv -ArgList @('python', 'install', $pyVer) | Out-Null
} else {
    Write-Step 'Python (offline, bundled CPython build)'
    $pyVer = (Get-Content (Join-Path $Offline 'python\VERSION')).Trim()
    Invoke-Native -Exe $uv -ArgList @('python', 'install', $pyVer, '--mirror', (Get-FileUrl (Join-Path $Offline 'python'))) | Out-Null
}
$venvOk = $false
if ((Test-Path $VenvPy) -and -not $Recreate) {
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $v = & $VenvPy -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>$null
    $ErrorActionPreference = $old
    $venvOk = ($LASTEXITCODE -eq 0 -and ($v -eq $pyVer -or $v -like "$pyVer.*"))   # online pin is minor-only (3.12)
}
if (-not $venvOk) {
    if (Test-Path (Join-Path $Root '.venv')) { Remove-Item (Join-Path $Root '.venv') -Recurse -Force }
    Invoke-Native -Exe $uv -ArgList @('venv', '--python', $pyVer, '--managed-python', (Join-Path $Root '.venv')) | Out-Null
}
Write-Ok ".venv (Python $pyVer)"

# ---------------------------------------------------------------------------------------------
if ($Online) {
    Write-Step 'Python packages (download; torch CPU build)'
    $pip = @('pip', 'install', '--python', $VenvPy, '--extra-index-url', $TorchIndex, '--index-strategy', 'unsafe-best-match')
    $reqs = @('-r', (Join-Path $Reqs 'win-cpu.lock.txt'))
    $extraLock = Join-Path $Reqs 'win-cpu-extra.lock.txt'
} else {
    Write-Step 'Python packages (offline wheelhouse)'
    $pip = @('pip', 'install', '--python', $VenvPy, '--offline', '--no-index', '--find-links', (Join-Path $Offline 'wheels'))
    $reqs = @('-r', (Join-Path $Offline 'requirements.lock.txt'))
    $extraLock = Join-Path $Offline 'requirements.extra.lock.txt'
}
if ($WithExtras) {
    if (Test-Path $extraLock) { $reqs += @('-r', $extraLock) } else { Write-Note 'bundle has no roadmap packages (prepared with -SkipRoadmap)' }
}
Invoke-Native -Exe $uv -ArgList ($pip + $reqs) | Out-Null
Invoke-Native -Exe $uv -ArgList ($pip + @('--no-deps', '-e', $Root)) | Out-Null
Write-Ok 'installed'

if ($WithExtras) {
    Write-Step 'Roadmap resources (unpack)'
    $ep = Get-ChildItem (Join-Path $Offline 'roadmap\energyplus') -Filter *.zip -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($ep) {
        $dst = Join-Path $ep.DirectoryName $ep.BaseName
        if (-not (Test-Path $dst)) { Expand-Archive $ep.FullName $dst -Force }
        Write-Ok "EnergyPlus -> $dst"
    }
    $esc = Join-Path $Root 'data\raw\esc50\ESC-50-master.zip'
    if ((Test-Path $esc) -and -not (Test-Path (Join-Path $Root 'data\raw\esc50\ESC-50-master'))) {
        Invoke-Native -Exe 'tar.exe' -ArgList @('-xf', $esc, '-C', (Join-Path $Root 'data\raw\esc50')) | Out-Null
    }
    if (Test-Path $esc) { Write-Ok 'ESC-50 -> data\raw\esc50\ESC-50-master' }
}

# ---------------------------------------------------------------------------------------------
if ($Online -and -not $SkipDocker) {
    Write-Step 'Docker images'
    Write-Note 'online mode: no image bundle - .\hs.ps1 sandbox-up builds the images (needs Docker Desktop)'
} elseif (-not $SkipDocker) {
    Write-Step 'Docker images'
    $ddBin = Join-Path $env:ProgramFiles 'Docker\Docker\resources\bin'
    if ((Test-Path $ddBin) -and ($env:Path -notlike "*$ddBin*")) { $env:Path = "$ddBin;$env:Path" }
    if (-not (Test-DockerUp)) {
        $dd = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
        if (Test-Path $dd) {
            Write-Host '    starting Docker Desktop (first start can take a few minutes; accept its dialogs if shown)'
            Start-Process $dd
            $deadline = (Get-Date).AddMinutes(5)
            while (-not (Test-DockerUp) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 5 }
        }
    }
    if (Test-DockerUp) {
        $bundle = Get-Content (Join-Path $Offline 'BUNDLE.json') -Raw | ConvertFrom-Json
        $missing = @($bundle.docker_images | Where-Object { -not (Test-DockerImage $_) })
        if ($missing.Count) {
            Invoke-Native -Exe 'docker' -ArgList @('load', '-i', (Join-Path $Offline 'docker\homeswarm-images.tar')) | Out-Null
        }
        Write-Ok "images: $($bundle.docker_images -join ', ')"
    } else {
        Write-Note 'Docker is not running - start Docker Desktop, then: .\hs.ps1 docker-load'
    }
}

# ---------------------------------------------------------------------------------------------
if (-not $SkipTests) {
    Write-Step 'Smoke test'
    $env:JAX_PLATFORMS = 'cpu'
    Invoke-Native -Exe $VenvPy -ArgList @('-c', "import jax, torch, zenoh, tinytuya, homeswarm, homeswarm.sim.env; print('jax', jax.__version__, jax.devices(), '| torch', torch.__version__)") | Out-Null
    Invoke-Native -Exe $VenvPy -ArgList @('-m', 'pytest', '-q', '-m', 'not slow and not docker', '-p', 'no:cacheprovider') | Out-Null
    Write-Ok 'tests passed'
}

Write-Host ''
Write-Host 'HomeSwarm is installed. Next:' -ForegroundColor Green
Write-Host '  .\hs.ps1 help            list all commands'
Write-Host '  .\hs.ps1 sandbox-up      22-container device sandbox -> http://localhost:8080'
Write-Host '  .\hs.ps1 e1              MARL training (CPU) + evaluation'
Write-Host '  .\hs.ps1 lab             TowerSwarm Lab -> http://localhost:8090, tab "Eksperimen" (Paket mahal)'
