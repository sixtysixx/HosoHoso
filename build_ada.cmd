@echo off
rem Build Swaggifier for this machine: Windows x64, CUDA 13.5, sm_89.
rem
rem   build_ada.cmd            configure build-ada (SWAGGIFIER_MODELS defaults to nemochonk;qwen4exp)
rem   build_ada.cmd build      build what was configured
rem   build_ada.cmd clean      remove build-ada
rem
rem Override the model set with:  set SWAGGIFIER_MODELS=all   (or "nemochonk;qwen4exp")
rem Extra arguments are passed to the first cmake configure.
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
  echo build_ada: vcvars64.bat not found - install Visual Studio 2022+ with the C++ workload
  exit /b 1
)
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "CUDAToolkit_ROOT=%CUDA_PATH%"
set "PATH=C:\Program Files\CMake\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%USERPROFILE%\.bun\bin;%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
cd /d "%~dp0"

if /I "%~1"=="clean" (
  if exist build-ada rmdir /s /q build-ada
  exit /b 0
)
if /I "%~1"=="build" (
  if not exist build-ada\CMakeCache.txt (
    echo build_ada: build-ada is not configured - run build_ada.cmd first
    exit /b 1
  )
  if not defined BUILD_JOBS set "BUILD_JOBS=8"
  cmake --build build-ada -j %BUILD_JOBS%
  exit /b %errorlevel%
)
if not defined SWAGGIFIER_MODELS set "SWAGGIFIER_MODELS=nemochonk;qwen4exp"

cmake -S . -B build-ada -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=89 ^
  "-DSWAGGIFIER_MODELS=%SWAGGIFIER_MODELS%" %*
