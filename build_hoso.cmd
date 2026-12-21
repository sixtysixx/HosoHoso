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
rem Command-line only: Explorer a double-click starts cmd with /c and this path.
echo %cmdcmdline% | "%SystemRoot%\System32\findstr.exe" /i /c:"/c" >nul
if errorlevel 1 goto :build_hoso_cli
echo %cmdcmdline% | "%SystemRoot%\System32\findstr.exe" /i /c:"%~nx0" >nul
if errorlevel 1 goto :build_hoso_cli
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
:build_hoso_cli
set "VCVARS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find VC\Auxiliary\Build\vcvars64.bat 2^>nul`) do set "VCVARS=%%i"
)
if not defined VCVARS (
  for %%v in (2022 2019) do (
    if not defined VCVARS for %%e in (Community Professional Enterprise BuildTools) do (
      if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\%%v\%%e\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\%%v\%%e\VC\Auxiliary\Build\vcvars64.bat"
    )
  )
)
if not defined VCVARS (
  echo build_hoso: vcvars64.bat not found - install Visual Studio 2022+ with the C++ workload
  exit /b 1
)
call "%VCVARS%" >nul
if errorlevel 1 (
  echo build_hoso: vcvars64.bat failed
  exit /b 1
)
if not defined CUDA_PATH (
  for /f "delims=" %%i in ('dir /b /o-n "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*" 2^>nul') do (
    if not defined CUDA_PATH if exist "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%i\bin\nvcc.exe" set "CUDA_PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%i"
  )
)
if defined CUDA_PATH set "CUDAToolkit_ROOT=%CUDA_PATH%"
set "PATH=%ProgramFiles%\CMake\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%USERPROFILE%\.bun\bin;%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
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
