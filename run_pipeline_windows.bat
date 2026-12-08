@echo off
REM ============================================================
REM  Quantitative Vesicle Analysis v7.0.8 - headless run
REM  Usage: drag a config .json file onto this batch file, or
REM         run:  run_pipeline_windows.bat "C:\path\to\config.json"
REM  With no argument it writes an example config you can edit.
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

if "%~1"=="" (
    echo No config supplied. Writing an example to experiment.json ...
    ".venv\Scripts\python.exe" run_pipeline.py --write-example-config "experiment.json"
    echo.
    echo Edit experiment.json, then drag it onto this batch file.
) else (
    ".venv\Scripts\python.exe" run_pipeline.py --config "%~1"
)

echo.
pause
endlocal
