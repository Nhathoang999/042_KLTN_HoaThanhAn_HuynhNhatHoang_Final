param([switch]$Quiet)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pidFile = Join-Path $root ".runtime-pids.json"

if (-not (Test-Path -LiteralPath $pidFile)) {
    if (-not $Quiet) { Write-Host "No packaged services are recorded as running." }
    exit 0
}

$pids = Get-Content -LiteralPath $pidFile -Raw | ConvertFrom-Json
foreach ($processId in @($pids.backend, $pids.frontend)) {
    if ($processId -and (Get-Process -Id $processId -ErrorAction SilentlyContinue)) {
        Stop-Process -Id $processId -Force
    }
}
Remove-Item -LiteralPath $pidFile -Force
if (-not $Quiet) { Write-Host "Backend and frontend stopped." -ForegroundColor Green }
