@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Run setup.bat first.
    pause
    exit /b 1
)
if not exist "bin\muse-glimmer-engine.exe" (
    echo [ERROR] bin\muse-glimmer-engine.exe not found. Run setup.bat or build.bat first.
    pause
    exit /b 1
)

if not defined MG_HOST set "MG_HOST=127.0.0.1"
if not defined MG_PORT set "MG_PORT=8000"
if not defined MG_CTX set "MG_CTX=1048576"
if not defined MG_PF_CHUNK set "MG_PF_CHUNK=2688"

echo Starting Muse Glimmer 1.5 PHOTON-gamma server...
echo Endpoint: http://%MG_HOST%:%MG_PORT%/v1
echo Health:   http://%MG_HOST%:%MG_PORT%/health
echo Close this window or run stop.bat to shut down cleanly.
echo.

.venv\Scripts\python.exe server\server.py
pause
