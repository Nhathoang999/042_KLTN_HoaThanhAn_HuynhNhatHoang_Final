$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root ".venv\Scripts\python.exe"
$logs = Join-Path $root "logs"
$pidFile = Join-Path $root ".runtime-pids.json"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing .venv. Run INSTALL.bat first."
}

New-Item -ItemType Directory -Force -Path $logs | Out-Null

if (Test-Path -LiteralPath $pidFile) {
    & (Join-Path $root "stop_all.ps1") -Quiet
}

$backend = Start-Process -FilePath $python `
    -ArgumentList @("-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8002", "--no-access-log") `
    -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logs "backend.stdout.log") `
    -RedirectStandardError (Join-Path $logs "backend.stderr.log") -PassThru

$frontend = Start-Process -FilePath $python `
    -ArgumentList @("-m", "http.server", "5173", "--bind", "127.0.0.1", "--directory", (Join-Path $root "frontend_dist")) `
    -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logs "frontend.stdout.log") `
    -RedirectStandardError (Join-Path $logs "frontend.stderr.log") -PassThru

@{ backend = $backend.Id; frontend = $frontend.Id } |
    ConvertTo-Json | Set-Content -LiteralPath $pidFile -Encoding UTF8

function Wait-Http([string]$Url, [string]$Name) {
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        if ($backend.HasExited -or $frontend.HasExited) {
            throw "$Name startup aborted because a process exited. Check logs/."
        }
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2
            if ($response.StatusCode -eq 200) { return }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    throw "$Name did not become ready: $Url"
}

try {
    Wait-Http "http://127.0.0.1:8002/video-status" "Backend"
    Wait-Http "http://127.0.0.1:5173" "Frontend"
} catch {
    & (Join-Path $root "stop_all.ps1") -Quiet
    throw
}

Start-Process "http://127.0.0.1:5173"
Write-Host "Fall Detection is running." -ForegroundColor Green
Write-Host "Frontend: http://127.0.0.1:5173"
Write-Host "Backend : http://127.0.0.1:8002"
Write-Host "Use STOP_APP.bat to stop both services."
