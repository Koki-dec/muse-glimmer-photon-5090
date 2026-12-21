@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo === Building muse-glimmer-engine (sm_120a / RTX 5090) ===

rem 1) Locate VS2022 vcvars64.bat
set "VCVARS="
if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    for /f "usebackq tokens=*" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if not defined VCVARS (
    for %%E in (BuildTools Community Professional Enterprise) do (
        if not defined VCVARS if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
            set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
        )
        if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
            set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
        )
    )
)
if not defined VCVARS (
    echo [ERROR] Visual Studio 2022 C++ Build Tools ^(vcvars64.bat^) not found.
    echo Install "Desktop development with C++" from Visual Studio 2022 Build Tools.
    exit /b 1
)

rem 2) Locate nvcc.exe (CUDA Toolkit 13.0+ required for sm_120a NVFP4)
set "NVCC="
if defined MG_NVCC if exist "%MG_NVCC%" set "NVCC=%MG_NVCC%"
if not defined NVCC if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" (
    "%CUDA_PATH%\bin\nvcc.exe" --version 2>nul | findstr /R /C:"release 1[3-9]\." >nul && set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
)
if not defined NVCC (
    for %%P in (v14* v13*) do (
        for /f "delims=" %%D in ('dir /b /ad /o-n "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%P" 2^>nul') do (
            if not defined NVCC if exist "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%D\bin\nvcc.exe" (
                set "NVCC=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%D\bin\nvcc.exe"
            )
        )
    )
)
if not defined NVCC (
    for /f "delims=" %%N in ('where nvcc.exe 2^>nul') do (
        if not defined NVCC (
            "%%N" --version 2>nul | findstr /R /C:"release 1[3-9]\." >nul && set "NVCC=%%N"
        )
    )
)
if not defined NVCC (
    echo [ERROR] CUDA Toolkit 13.0+ ^(nvcc.exe^) not found.
    echo Install CUDA Toolkit 13.0 or newer, or set CUDA_PATH before running build.bat.
    exit /b 1
)

echo Using vcvars64: !VCVARS!
echo Using nvcc:     !NVCC!

call "!VCVARS!" >nul || exit /b 1
if not exist "%~dp0bin" mkdir "%~dp0bin"
pushd "%~dp0engine" || exit /b 1

"!NVCC!" -O3 --use_fast_math -std=c++17 -DMG_PHOTON_KV ^
    -gencode arch=compute_120a,code=sm_120a ^
    -allow-unsupported-compiler ^
    -Xcompiler "/O2 /EHsc /utf-8" ^
    main.cu -lcublasLt -lcublas -lshell32 -o "%~dp0bin\muse-glimmer-engine.exe"
set "RC=!ERRORLEVEL!"
popd

if not "!RC!"=="0" (
    echo [ERROR] Build failed ^(exit code !RC!^).
    exit /b !RC!
)
echo [OK] Built bin\muse-glimmer-engine.exe
endlocal
