@echo off
rem Setup and launch entrypoint for Swaggifier and Swaggifier GUI.
rem
rem   setup_ada.cmd              Sets up environment and launches server with NemoChonk Nano (default)
rem   setup_ada.cmd --swaggifier Launches the Swaggifier compression and quantization Wails desktop GUI
rem   setup_ada.cmd --swaggifier     Launches with Qwen4 pack instead of NemoChonk
rem
setlocal
cd /d "%~dp0"

if /I "%~1"=="--swaggifier" (
  shift
  echo Launching Swaggifier compression GUI...
  if exist "tools\compress\gui\bin\swaggifier.exe" (
    start "" "tools\compress\gui\bin\swaggifier.exe"
    exit /b 0
  )
  if exist "tools\compress\gui\frontend\package.json" (
    echo Building/starting Swaggifier GUI...
    cd tools\compress\gui
    where wails3 >nul 2>nul
    if not errorlevel 1 (
      wails3 dev
      exit /b %errorlevel%
    )
    echo wails3 CLI not found. Please install wails3 or build manually in tools\compress\gui
    exit /b 1
  )
  echo Swaggifier GUI source not found in tools\compress\gui
  exit /b 1
)

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" setup.py %*
  exit /b %errorlevel%
)

where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    py -3.12 setup.py %*
    exit /b %errorlevel%
  )
)

where python >nul 2>nul
if not errorlevel 1 (
  python setup.py %*
  exit /b %errorlevel%
)

echo setup_ada: Python not found - install Python 3.12+ or uv
exit /b 1
