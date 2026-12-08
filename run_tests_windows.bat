@echo off
REM ============================================================
REM  Quantitative Vesicle Analysis v7.0.8 - run the regression tests
REM  Confirms the measurement path behaves correctly on this PC.
REM ============================================================
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: no virtual environment found. Run setup_windows.bat first.
    pause
    exit /b 1
)

chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set QT_QPA_PLATFORM=offscreen

".venv\Scripts\python.exe" run_regression_tests.py
echo.
pause
endlocal
