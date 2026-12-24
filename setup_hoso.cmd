@echo off
rem Setup and launch entrypoint for HosoHoso and HosoHoso GUI.
rem
rem   setup_hoso.cmd              Sets up environment and launches server with NemoChonk Nano (default)
rem   setup_hoso.cmd --hosohoso   Launches the HosoHoso compression and quantization Wails desktop GUI
rem
setlocal
rem Command-line only: Explorer a double-click starts cmd with /c and this path.
echo %cmdcmdline% | "%SystemRoot%\System32\findstr.exe" /i /c:"/c" >nul
if errorlevel 1 goto :setup_hoso_cli
echo %cmdcmdline% | "%SystemRoot%\System32\findstr.exe" /i /c:"%~nx0" >nul
if errorlevel 1 goto :setup_hoso_cli
echo.
echo   ##############################################################
echo   #                                                            #
echo   #   WARNING: RUN THIS LAUNCHER FROM A COMMAND LINE ONLY      #
echo   #                                                            #
echo   #   Double-clicking does not run it.                         #
echo   #   Open Command Prompt (cmd) or PowerShell in this folder   #
echo   #   and run:                                                 #
echo   #                                                            #
echo   ##############################################################
echo.
echo       %~nx0
echo.
pause
echo bypassing lol
pause
rem exit /b 1
rem why doesnt this work on pwsh.exe
:setup_hoso_cli
cd /d "%~dp0"

if /I "%~1"=="--hosohoso" (
  shift
  echo Launching HosoHoso compression GUI...
  if exist "tools\hosohoso\gui\bin\hosohoso.exe" (
    start "" "tools\hosohoso\gui\bin\hosohoso.exe"
    exit /b 0
  )
  if exist "tools\hosohoso\gui\frontend\package.json" (
    echo Building/starting HosoHoso GUI...
    cd tools\hosohoso\gui
    where wails3 >nul 2>nul
    if not errorlevel 1 (
      wails3 dev
      exit /b %errorlevel%
    )
    echo wails3 CLI not found. Please install wails3 or build manually in tools\hosohoso\gui
    exit /b 1
  )
  echo HosoHoso GUI source not found in tools\hosohoso\gui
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

where uv >nul 2>nul
if not errorlevel 1 (
  uv run --python 3.12 python setup.py %*
  exit /b %errorlevel%
)

echo setup_hoso: Python not found - install Python 3.12+ or uv
exit /b 1
