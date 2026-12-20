@echo off
rem Ada server launcher.
rem
rem   serve_ada.cmd                     swaggifier serve --config swaggifier_config.json (NemoChonk Nano, full 1M context)
rem   serve_ada.cmd --swaggifier            swaggifier serve --config configs\qwen4_ada.json (Qwen4 .swaggifier pack)
rem   serve_ada.cmd --config FILE ...   any Swaggifier v2 JSON config; extra flags go to swaggifier serve
rem
setlocal
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" tools\serve_ada.py %*
  exit /b %errorlevel%
)

where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    py -3 tools\serve_ada.py %*
    exit /b %errorlevel%
  )
)

where python >nul 2>nul
if not errorlevel 1 (
  python tools\serve_ada.py %*
  exit /b %errorlevel%
)

echo serve_ada: Python not found - install Python 3.12+ or run setup_ada.cmd
exit /b 1
