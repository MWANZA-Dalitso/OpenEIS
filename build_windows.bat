@echo off
REM Builds dist\OpenEIS\OpenEIS.exe and a desktop shortcut.
REM Needs Python 3.10-3.13 from python.org (tick "Add python.exe to PATH").
setlocal
cd /d "%~dp0"

REM prefer Python 3.12 if it is installed (all dependencies have wheels for it)
set "PY=python"
where py >nul 2>nul && (
    py -3.12 --version >nul 2>nul && (set "PY=py -3.12") || (set "PY=py -3")
)

echo [1/4] Creating build environment...
%PY% -m venv .build-venv || goto :error
call .build-venv\Scripts\activate.bat

echo [2/4] Installing dependencies...
python -m pip install --upgrade pip >nul
python -m pip install -r requirements-desktop.txt pyinstaller || goto :error

echo [3/4] Building OpenEIS.exe (takes a few minutes)...
pyinstaller packaging\openeis.spec --noconfirm --clean || goto :error

echo Checking the built app...
start /wait "" dist\OpenEIS\OpenEIS.exe --selftest selftest.txt
type selftest.txt
findstr /c:"PASS" selftest.txt >nul || goto :error

echo [4/4] Creating desktop shortcut...
powershell -NoProfile -Command ^
  "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\OpenEIS.lnk');" ^
  "$s.TargetPath='%CD%\dist\OpenEIS\OpenEIS.exe'; $s.WorkingDirectory='%CD%\dist\OpenEIS'; $s.Save()"

echo.
echo Done. Start OpenEIS from the desktop shortcut or dist\OpenEIS\OpenEIS.exe
echo You can copy the whole dist\OpenEIS folder to another PC; Python is not needed there.
pause
exit /b 0

:error
echo.
echo Build failed. Scroll up for the first error message.
pause
exit /b 1
