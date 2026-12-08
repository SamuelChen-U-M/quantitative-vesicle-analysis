@echo off
REM ============================================================
REM  Quantitative Vesicle Analysis v7.0.8 - enable NVIDIA GPU support
REM
REM  "pip install cellpose" pulls the CPU-only build of PyTorch on
REM  Windows, because the CUDA builds live on a separate package
REM  index. This script checks for an NVIDIA GPU, then replaces the
REM  CPU build with the matching CUDA build.
REM
REM  Run setup_windows.bat first. Nothing else is touched.
REM ============================================================
setlocal enabledelayedexpansion

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: no virtual environment found. Run setup_windows.bat first.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Step 1 of 4: is there an NVIDIA GPU in this machine?
echo ============================================================
echo.

nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA driver responded to nvidia-smi.
    echo.
    echo That means one of:
    echo   - this PC has no NVIDIA GPU ^(integrated Intel/AMD graphics only^)
    echo   - the NVIDIA driver is not installed
    echo.
    echo CUDA cannot be enabled in either case. Cellpose will keep
    echo working on the CPU; it is just slower. Untick "Use GPU" in
    echo Tab 2 to stop it trying.
    echo.
    pause
    exit /b 1
)

nvidia-smi
echo.
echo Read the "CUDA Version" in the top-right of that table. It is the
echo highest CUDA your driver supports, and it does NOT need CUDA to be
echo installed separately.
echo.

echo ============================================================
echo  Step 2 of 4: which PyTorch is installed now?
echo ============================================================
echo.
".venv\Scripts\python.exe" -c "import torch; print('torch', torch.__version__); print('CUDA build:', torch.version.cuda or 'NONE - this is the CPU-only build'); print('GPU visible to torch:', torch.cuda.is_available())"
echo.

echo ============================================================
echo  Step 3 of 4: install the CUDA build
echo ============================================================
echo.
echo   [1] CUDA 12.8  - driver reports CUDA 12.8 or newer  ^(try this first^)
echo   [2] CUDA 12.6  - driver reports CUDA 12.6 or 12.7
echo   [3] CUDA 11.8  - older driver or older GPU
echo   [4] Cancel
echo.
set /p CHOICE="Enter 1, 2, 3 or 4: "

if "%CHOICE%"=="1" set "WHEEL=cu128"
if "%CHOICE%"=="2" set "WHEEL=cu126"
if "%CHOICE%"=="3" set "WHEEL=cu118"
if "%CHOICE%"=="4" exit /b 0
if not defined WHEEL (
    echo Invalid choice.
    pause
    exit /b 1
)

echo.
echo Removing the CPU-only build ...
".venv\Scripts\python.exe" -m pip uninstall -y torch torchvision torchaudio

echo.
echo Installing the %WHEEL% build. This is a 2-3 GB download.
echo.
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/%WHEEL%
if errorlevel 1 (
    echo.
    echo ERROR: installation failed. If pip could not find a matching
    echo version, try a lower CUDA option, or check the selector at
    echo https://pytorch.org/get-started/locally/
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Step 4 of 4: verify
echo ============================================================
echo.
".venv\Scripts\python.exe" -c "import torch; ok = torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA build', torch.version.cuda); print('GPU visible to torch:', ok); print('GPU:', torch.cuda.get_device_name(0)) if ok else print('STILL NOT VISIBLE - see the note below')"

echo.
echo If the GPU is now visible, relaunch the application and re-run Tab 2.
echo Expect roughly 1-3 seconds per image instead of 30-60.
echo.
echo If it is still not visible, the driver is likely older than the CUDA
echo build you chose. Re-run this script and pick a lower option.
echo.
pause
endlocal
