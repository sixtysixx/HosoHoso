@echo off
rem Build HosoHoso for this machine: Windows x64, CUDA 13.5, sm_89.
rem
rem   build_hoso.cmd            configure build-hoso (HOSOHOSO_MODELS defaults to all)
rem   build_hoso.cmd build      build what was configured
rem   build_hoso.cmd clean      remove build-hoso
rem
rem Override the model set with:  set HOSOHOSO_MODELS=nemochonk;qwen4exp   (or "all")
rem Extra arguments are passed to the first cmake configure.
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
  echo build_hoso: vcvars64.bat not found - install Visual Studio 2022+ with the C++ workload
  exit /b 1
)
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "CUDAToolkit_ROOT=%CUDA_PATH%"
set "PATH=C:\Program Files\CMake\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%USERPROFILE%\.bun\bin;%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
cd /d "%~dp0"

if /I "%~1"=="clean" (
  if exist build-hoso rmdir /s /q build-hoso
  exit /b 0
)
if /I "%~1"=="build" (
  if not exist build-hoso\CMakeCache.txt (
    echo build_hoso: build-hoso is not configured - run build_hoso.cmd first
    exit /b 1
  )
  if not defined BUILD_JOBS set "BUILD_JOBS=8"
  cmake --build build-hoso -j %BUILD_JOBS%
  exit /b %errorlevel%
)
if not defined HOSOHOSO_MODELS set "HOSOHOSO_MODELS=all"

cmake -S . -B build-hoso -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=89 ^
  "-DHOSOHOSO_MODELS=%HOSOHOSO_MODELS%" %*
