# Sets up Voice X AI on the first run, then starts the backend and the web app.
# Usage: .\start.ps1      Stop with Ctrl+C.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root 'backend\venv\Scripts\python.exe'
$backendPort = 8765
$webPort = 5180

function Invoke-Step([string]$Name, [scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$Name failed." }
}

foreach ($port in $backendPort, $webPort) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $port is already in use. Is Voice X AI already running?"
    }
}

if (-not (Test-Path $python)) {
    Write-Host 'Creating the Python environment (first run only, takes a few minutes)...'
    Invoke-Step 'Creating the environment' { python -m venv (Join-Path $root 'backend\venv') }
    Invoke-Step 'Installing Python packages' { & $python -m pip install -r (Join-Path $root 'backend\requirements.txt') }
}
Invoke-Step 'Downloading the voice model' { & $python (Join-Path $root 'scripts\download_models.py') }

if (-not (Test-Path (Join-Path $root 'frontend\node_modules'))) {
    Write-Host 'Installing the web app (first run only)...'
    Invoke-Step 'Installing the web app' { npm.cmd --prefix (Join-Path $root 'frontend') ci }
}

$backend = Start-Process $python "-m uvicorn main:app --host 127.0.0.1 --port $backendPort" `
    -WorkingDirectory (Join-Path $root 'backend') -NoNewWindow -PassThru
try {
    Write-Host 'Loading the voice model...'
    while (-not (Get-NetTCPConnection -LocalPort $backendPort -State Listen -ErrorAction SilentlyContinue)) {
        if ($backend.HasExited) { throw 'The backend stopped. The messages above say why.' }
        Start-Sleep -Milliseconds 500
    }
    Write-Host "`nOpen http://localhost:$webPort in your browser. Press Ctrl+C to stop.`n"
    npm.cmd --prefix (Join-Path $root 'frontend') run dev
}
finally {
    # The venv's python.exe is a launcher, so stop its child process too.
    taskkill /PID $backend.Id /T /F 2>$null | Out-Null
}
