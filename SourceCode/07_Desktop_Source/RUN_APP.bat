@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1"
if errorlevel 1 (
  echo.
  echo Application startup failed. Review logs in the logs folder.
  pause
  exit /b 1
)
pause
