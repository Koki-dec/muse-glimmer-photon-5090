@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ================================================================
echo  Muse Glimmer 1.5 PHOTON-gamma (Desktop RTX 5090 32GB) Setup
echo ================================================================

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10+ not found in PATH. Install Python 3.12 first.
    pause
    exit /b 1
)

python server\check_env.py
if errorlevel 2 (
    echo.
    set /p CONT="Hardware warnings detected. Continue anyway? [y/N]: "
    if /i not "!CONT!"=="y" exit /b 2
) else if errorlevel 1 (
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [1/4] Creating Python virtual environment ^(.venv^)...
    python -m venv .venv || goto :err
) else (
    echo [1/4] Reusing existing .venv
)

echo.
echo [2/4] Installing Python packages...
.venv\Scripts\python.exe -m pip install --upgrade pip >nul
.venv\Scripts\pip.exe install -r requirements.txt || goto :err

echo.
echo [3/4] Downloading official Meta weights from HuggingFace (~19 GB)...
.venv\Scripts\python.exe download_models.py || goto :err

echo.
if exist "bin\muse-glimmer-engine.exe" (
    echo [4/4] bin\muse-glimmer-engine.exe already exists, skipping compile.
) else (
    echo [4/4] Compiling CUDA engine ^(sm_120a^)...
    call "%~dp0build.bat" || goto :err
)

echo.
echo ================================================================
echo  Setup complete! Run start.bat to launch the OpenAI API server.
echo  Endpoint: http://127.0.0.1:8000/v1
echo ================================================================
pause
exit /b 0

:err
echo.
echo [ERROR] Setup failed. See output above.
pause
exit /b 1
