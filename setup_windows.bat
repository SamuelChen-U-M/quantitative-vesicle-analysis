@echo off
REM ============================================================
REM  Quantitative Vesicle Analysis v7.0.8 - first-time Windows setup
REM  Double-click this file once. It creates a local .venv next
REM  to these scripts and installs everything in requirements.txt.
REM ============================================================
setlocal

REM Work from this file's own folder, so the path may contain spaces
REM and the shortcut may be launched from anywhere.
cd /d "%~dp0"

echo.
echo ============================================================
echo  Quantitative Vesicle Analysis v7.0.8 - setup
echo  Folder: %CD%
echo ============================================================
echo.

REM Prefer the py launcher, which is what the python.org installer provides.
set "PYTHON_CMD="
py -3 --version >nul 2>&1 && set "PYTHON_CMD=py -3"
if not defined PYTHON_CMD (
    python --version >nul 2>&1 && set "PYTHON_CMD=python"
)
if not defined PYTHON_CMD (
    echo ERROR: Python was not found.
    echo.
    echo Install Python 3.9 or newer from https://www.python.org/downloads/
    echo IMPORTANT: tick "Add python.exe to PATH" in the installer.
    echo.
    pause
    exit /b 1
)

echo Using: %PYTHON_CMD%
%PYTHON_CMD% --version
echo.

if exist ".venv\Scripts\python.exe" (
    echo A virtual environment already exists in .venv
    echo Delete that folder first if you want a clean rebuild.
    echo.
) else (
    echo Creating virtual environment in .venv ...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 (
        echo ERROR: could not create the virtual environment.
        pause
        exit /b 1
    )
)

echo.
echo Installing packages. This pulls in PyTorch and Cellpose,
echo so expect 5-15 minutes and a few GB of downloads.
echo.
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: package installation failed. Scroll up for the reason.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Verifying the installation
echo ============================================================
".venv\Scripts\python.exe" check_dependencies.py

echo.
echo ============================================================
echo  Checking GPU support
echo ============================================================
echo.
REM pip installs the CPU-only build of PyTorch on Windows. Say so plainly
REM here rather than letting a segmentation run take an hour instead of a
REM few minutes with nobody knowing why.
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU detected. Cellpose will run on the CPU.
    echo Expect roughly 30-60 seconds per image.
) else (
    ".venv\Scripts\python.exe" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul
    if errorlevel 1 (
        echo An NVIDIA GPU is present, but pip installed the CPU-only
        echo build of PyTorch. Cellpose would run about 20x slower.
        echo.
        echo   Run enable_gpu_windows.bat to fix this.
        echo.
    ) else (
        echo GPU support is active.
    )
)

echo.
echo ============================================================
echo  Setup finished. Double-click launch_vesicle_analysis.bat
echo  to start the application.
echo ============================================================
echo.
pause
endlocal
