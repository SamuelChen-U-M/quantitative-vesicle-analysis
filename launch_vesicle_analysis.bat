@echo off
REM ============================================================
REM  Quantitative Vesicle Analysis v7.0.8 - launcher
REM  Double-click to start the six-step application.
REM  Run setup_windows.bat once before the first launch.
REM ============================================================
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo ERROR: no virtual environment found in this folder.
    echo.
    echo Run setup_windows.bat first.
    echo.
    pause
    exit /b 1
)

REM pythonw.exe launches the GUI without leaving a console window behind.
start "" ".venv\Scripts\pythonw.exe" "vesicle_analysis_gui.py"
endlocal
