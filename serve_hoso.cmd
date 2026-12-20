@echo off
rem HosoHoso server launcher.
rem
rem   serve_hoso.cmd                     hosohoso serve --config hosohoso_config.json (NemoChonk Nano, full 1M context)
rem   serve_hoso.cmd --hosohoso            hosohoso serve --config configs\qwen4_hoso.json (Qwen4 .hosohoso pack)
rem   serve_hoso.cmd --config FILE ...   any HosoHoso v2 JSON config; extra flags go to hosohoso serve
rem
setlocal
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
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
