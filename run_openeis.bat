@echo off
REM Runs OpenEIS from source without building an .exe.
REM First run installs the dependencies into .venv (one or two minutes).
setlocal
cd /d "%~dp0"
REM prefer Python 3.12 if it is installed (all dependencies have wheels for it)
set "PY=python"
where py >nul 2>nul && (
    py -3.12 --version >nul 2>nul && (set "PY=py -3.12") || (set "PY=py -3")
)
if not exist .venv\Scripts\python.exe (
    echo Setting up OpenEIS for the first time...
    %PY% -m venv .venv || goto :error
    .venv\Scripts\python -m pip install --upgrade pip >nul
    .venv\Scripts\python -m pip install -r requirements-desktop.txt || goto :error
)
start "" .venv\Scripts\pythonw -m openeis.desktop %*
exit /b 0
:error
echo Setup failed. Is Python 3.10-3.13 installed and on PATH?
pause
exit /b 1
