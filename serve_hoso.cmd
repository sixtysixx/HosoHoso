@echo off
rem HosoHoso server launcher.
rem
rem   serve_hoso.cmd                     hosohoso serve --config hosohoso_config.json (Qwen4 NVFP4, 256k context, vision)
rem   serve_hoso.cmd --hosohoso            same local Qwen4 NVFP4 config (alias)
rem   serve_hoso.cmd --config FILE ...   any HosoHoso v2 JSON config; extra flags go to hosohoso serve
rem
setlocal
rem Command-line only: Explorer a double-click starts cmd with /c and this path.
echo %cmdcmdline% | "%SystemRoot%\System32\findstr.exe" /i /c:"/c" >nul
if errorlevel 1 goto :serve_hoso_cli
echo %cmdcmdline% | "%SystemRoot%\System32\findstr.exe" /i /c:"%~nx0" >nul
if errorlevel 1 goto :serve_hoso_cli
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
exit /b 1
:serve_hoso_cli
if not defined CUDA_PATH (
  for /f "delims=" %%i in ('dir /b /o-n "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*" 2^>nul') do (
    if not defined CUDA_PATH if exist "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%i\bin\nvcc.exe" set "CUDA_PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%i"
  )
)
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" tools\serve_hoso.py %*
  exit /b %errorlevel%
)

where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    py -3 tools\serve_hoso.py %*
    exit /b %errorlevel%
  )
)

where python >nul 2>nul
if not errorlevel 1 (
  python tools\serve_hoso.py %*
  exit /b %errorlevel%
)

echo serve_hoso: Python not found - install Python 3.12+ or run setup_hoso.cmd
exit /b 1
