@echo off
rem Serve a .basalt pack through the OpenAI/Anthropic-compatible server.
rem
rem   serve_ada.cmd                       uses basalt_config.json
rem   serve_ada.cmd --config FILE ...     any other config, plus engine flags
rem
rem Engine flags go after --config (they are forwarded to basalt.exe serve):
rem   serve_ada.cmd --config basalt_config.json --expert-cache 900 --spec 0
setlocal
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
cd /d "%~dp0"

if not exist bin\basalt.exe (
  echo serve_ada: bin\basalt.exe not found - run build_ada.cmd build
  exit /b 1
)
echo %* | findstr /C:"--config" >nul
if errorlevel 1 (
  if not exist basalt_config.json (
    echo serve_ada: basalt_config.json is missing - pass --config FILE
    exit /b 1
  )
  bin\basalt.exe serve --config basalt_config.json %*
) else (
  bin\basalt.exe serve %*
)
exit /b %errorlevel%
