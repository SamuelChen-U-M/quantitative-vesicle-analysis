@echo off
REM ============================================================
REM  Quantitative Vesicle Analysis v7.0.8 - launcher with a visible log
REM  Use this instead of launch_vesicle_analysis.bat when the
REM  application will not start, so error messages stay on screen.
REM ============================================================
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: no virtual environment found. Run setup_windows.bat first.
    pause
    exit /b 1
)

REM UTF-8 so log lines with micron signs and arrows render correctly.
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

".venv\Scripts\python.exe" vesicle_analysis_gui.py
echo.
echo Application closed with exit code %errorlevel%.
pause
endlocal
