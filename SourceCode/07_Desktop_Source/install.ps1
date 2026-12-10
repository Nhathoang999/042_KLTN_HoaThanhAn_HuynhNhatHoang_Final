$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        & $launcher.Source -3.11 -m venv (Join-Path $root ".venv")
    } else {
        $python = Get-Command python.exe -ErrorAction SilentlyContinue
        if (-not $python) {
            throw "Python 3.11 is required. Install it from python.org and enable the Python launcher."
        }
        & $python.Source -m venv (Join-Path $root ".venv")
    }
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    throw "Virtual environment creation failed: $venvPython"
}

& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
& $venvPython -m pip install -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }

$envFile = Join-Path $root ".env"
if (-not (Test-Path -LiteralPath $envFile)) {
    Copy-Item -LiteralPath (Join-Path $root ".env.example") -Destination $envFile
}

& $venvPython -c "from backend.pmg_inference import PMGTransformerPredictor; p=PMGTransformerPredictor(); print(f'Model ready; threshold={p.threshold:.3f}')"
if ($LASTEXITCODE -ne 0) { throw "Model smoke test failed" }

Write-Host "Ready. Double-click RUN_APP.bat." -ForegroundColor Green
