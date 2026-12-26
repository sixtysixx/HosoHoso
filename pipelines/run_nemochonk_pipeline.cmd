@echo off
setlocal EnableExtensions
rem HosoHoso NemoChonk-Nano-95B-A7B pipeline launcher (Windows).
rem
rem Stages:
rem   1/6 Download HF checkpoint (default: abliterated mrfakename checkpoint with base vision/MTP intact)
rem   2/6 Convert HF checkpoint to GGUF + optional mmproj for Pixtral vision (llama.cpp NemoChonk PR #35028)
rem   3/6 Optional HosoNuke direction abliteration (--abliterate direction; default is prebaked abliterated HF)
rem   4/6 Calibration text + llama-imatrix (optional, CPU-safe defaults)
rem   5/6 HosoHoso compression (--nemochonk) and quantization at TARGET_BPW (default 4.0)
rem   6/6 Pack final GGUF to .hosohoso and keep mmproj beside it for GGUF vision serving
rem
rem No MergeKit stage: no NemoChonk-Nano-95B-A7B mergekits were found online (checked 2026-12-25).
rem MergeKit is deliberately skipped. The Basalt pack at jesdga/Mistral-5-Nano-Basalt is a .basalt
rem inference pack, not a HosoHoso input; this pipeline uses the HF consolidated checkpoint instead.
rem
rem Flags:
rem   --repo REPO                  HF repo ID/URL (default depends on --abliterate)
rem   --out-dir DIR                Output root (default: out\nemochonk-nano-95b-a7b)
rem   --hf-dir DIR                 HF snapshot dir (default: OUT_DIR\hf-source)
rem   --abliterate MODE            prebaked|none|direction (default: prebaked)
rem   --abliteration-repo REPO     Prebaked abliterated HF repo
rem   --direction FILE             Refusal direction .npy/.npz for --abliterate direction
rem   --layer N                    Direction layer for --abliterate direction (default: 16)
rem   --strength F                 Ablation strength for --abliterate direction (default: 1.4)
rem   --target-bpw F               Compression target bits per weight (default: 4.0)
rem   --llama-src DIR              llama.cpp source with convert_hf_to_gguf.py (default: auto)
rem   --llama-dir DIR              llama.cpp bin dir with llama-quantize/imatrix (default: auto)
rem   --calibration FILE           Calibration text (default: generated from repo docs)
rem   --imatrix FILE               Importance matrix output (default: OUT_DIR\nemochonk-imatrix.gguf)
rem   --imatrix-chunks N           Calibration chunks for llama-imatrix (default: 8)
rem   --skip-imatrix               Skip imatrix generation/use
rem   --skip-vision                Skip mmproj conversion
rem   --skip-download              Skip stage 1
rem   --skip-convert               Skip stage 2
rem   --skip-compress              Skip stage 5
rem   --skip-pack                  Skip stage 6
rem   --force-download             Re-download HF files
rem   --force-rerun                Rerun generated stages
rem   --alloc-search               Pass --alloc-search to auto_compress.py
rem   --dry-run                    Print resolved commands only
rem   --verbose                    Print commands
rem   -h, --help                   This help
rem
rem Environment overrides: REPO, OUT_DIR, HF_DIR, ABLITERATE, ABLITERATION_REPO, ABL_DIR,
rem ABL_LAYER, ABL_STRENGTH, TARGET_BPW, LLAMA_SRC, LLAMA_DIR, CALIBRATION, IMATRIX,
rem IMATRIX_CHUNKS, SKIP_IMATRIX, SKIP_VISION, SKIP_DOWNLOAD, SKIP_CONVERT, SKIP_COMPRESS,
rem SKIP_PACK, FORCE_DOWNLOAD, FORCE_RERUN, ALLOC_SEARCH, DRY_RUN, VERBOSE.

cd /d "%~dp0.."

if not defined ABLITERATE set "ABLITERATE=prebaked"
if not defined ABLITERATION_REPO set "ABLITERATION_REPO=mrfakename/NemoChonk-Nano-95B-A7B-Preview-abliterated"
if not defined OUT_DIR set "OUT_DIR=out\nemochonk-nano-95b-a7b"
if not defined TARGET_BPW set "TARGET_BPW=4.0"
if not defined ABL_LAYER set "ABL_LAYER=16"
if not defined ABL_STRENGTH set "ABL_STRENGTH=1.4"
if not defined IMATRIX_CHUNKS set "IMATRIX_CHUNKS=8"
if not defined CALIBRATION_AUTO set "CALIBRATION_AUTO=1"
if not defined SKIP_IMATRIX set "SKIP_IMATRIX=0"
if not defined SKIP_VISION set "SKIP_VISION=0"
if not defined SKIP_DOWNLOAD set "SKIP_DOWNLOAD=0"
if not defined SKIP_CONVERT set "SKIP_CONVERT=0"
if not defined SKIP_COMPRESS set "SKIP_COMPRESS=0"
if not defined SKIP_PACK set "SKIP_PACK=0"
if not defined FORCE_DOWNLOAD set "FORCE_DOWNLOAD=0"
if not defined FORCE_RERUN set "FORCE_RERUN=0"
if not defined ALLOC_SEARCH set "ALLOC_SEARCH=0"
if not defined DRY_RUN set "DRY_RUN=0"
if not defined VERBOSE set "VERBOSE=0"

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--repo" (
  set "REPO=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--out-dir" (
  set "OUT_DIR=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--hf-dir" (
  set "HF_DIR=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--abliterate" (
  set "ABLITERATE=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--abliteration-repo" (
  set "ABLITERATION_REPO=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--direction" (
  set "ABL_DIR=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--layer" (
  set "ABL_LAYER=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--strength" (
  set "ABL_STRENGTH=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--target-bpw" (
  set "TARGET_BPW=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--llama-src" (
  set "LLAMA_SRC=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--llama-dir" (
  set "LLAMA_DIR=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--calibration" (
  set "CALIBRATION=%~2"
  set "CALIBRATION_AUTO=0"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--imatrix" (
  set "IMATRIX=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--imatrix-chunks" (
  set "IMATRIX_CHUNKS=%~2"
  shift
  shift
  goto :parse_args
)
if /i "%~1"=="--skip-imatrix" (
  set "SKIP_IMATRIX=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--skip-vision" (
  set "SKIP_VISION=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--skip-download" (
  set "SKIP_DOWNLOAD=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--skip-convert" (
  set "SKIP_CONVERT=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--skip-compress" (
  set "SKIP_COMPRESS=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--skip-pack" (
  set "SKIP_PACK=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--force-download" (
  set "FORCE_DOWNLOAD=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--force-rerun" (
  set "FORCE_RERUN=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--alloc-search" (
  set "ALLOC_SEARCH=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--dry-run" (
  set "DRY_RUN=1"
  shift
  goto :parse_args
)
if /i "%~1"=="--verbose" (
  set "VERBOSE=1"
  shift
  goto :parse_args
)
if /i "%~1"=="-h" goto :print_help
if /i "%~1"=="--help" goto :print_help
echo [ERROR] Unknown flag: %~1
goto :bad_usage

:print_help
echo Runs the HosoHoso NemoChonk-Nano-95B-A7B pipeline.
echo   --repo REPO --out-dir DIR --abliterate prebaked^|none^|direction
echo   --direction FILE --layer N --strength F --target-bpw F
echo   --llama-src DIR --llama-dir DIR --calibration FILE --imatrix FILE
echo   --skip-imatrix --skip-vision --skip-download --skip-convert --skip-compress --skip-pack
echo   --force-download --force-rerun --alloc-search --dry-run --verbose
exit /b 0

:bad_usage
exit /b 1

:args_done
if not "%ABLITERATE%"=="prebaked" if not "%ABLITERATE%"=="none" if not "%ABLITERATE%"=="direction" (
  echo [ERROR] --abliterate must be prebaked, none or direction.
  exit /b 1
)
if not defined REPO (
  if /i "%ABLITERATE%"=="prebaked" (set "REPO=%ABLITERATION_REPO%") else (set "REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview")
)
if not defined HF_DIR set "HF_DIR=%OUT_DIR%\hf-source"
if not defined CALIBRATION set "CALIBRATION=%OUT_DIR%\nemochonk-calibration.txt"
if not defined IMATRIX set "IMATRIX=%OUT_DIR%\nemochonk-imatrix.gguf"
set "CONFIG_OUT=%OUT_DIR%\hosohoso_nemochonk_config.json"
if not defined LLAMA_SRC (
  if exist "temp\localai-rerun\llama.cpp-build-src\convert_hf_to_gguf.py" (
    set "LLAMA_SRC=temp\localai-rerun\llama.cpp-build-src"
  ) else if exist "artifacts\llama.cpp\convert_hf_to_gguf.py" (
    set "LLAMA_SRC=artifacts\llama.cpp"
  )
)
if not defined LLAMA_SRC (
  echo [ERROR] llama.cpp source with convert_hf_to_gguf.py not found; pass --llama-src.
  exit /b 1
)
set "CONVERT_SCRIPT=%LLAMA_SRC%\convert_hf_to_gguf.py"
if not exist "%CONVERT_SCRIPT%" (
  echo [ERROR] Missing conversion script: %CONVERT_SCRIPT%
  exit /b 1
)
if not defined LLAMA_DIR set "LLAMA_DIR=%LLAMA_SRC%\build\bin"
if not exist "%LLAMA_DIR%\llama-quantize.exe" (
  if exist "bin\llama\llama-quantize.exe" set "LLAMA_DIR=bin\llama"
)
if not exist "%LLAMA_DIR%\llama-quantize.exe" (
  echo [ERROR] llama-quantize.exe not found in %LLAMA_DIR%; pass --llama-dir.
  exit /b 1
)
if "%ABLITERATE%"=="direction" if not defined ABL_DIR (
  echo [ERROR] --abliterate direction needs --direction FILE.
  exit /b 1
)

set "MODEL_NAME=NemoChonk-Nano-95B-A7B-Preview"
set "BF16_GGUF=%OUT_DIR%\%MODEL_NAME%-BF16.gguf"
set "MMPROJ_GGUF=%OUT_DIR%\mmproj-%MODEL_NAME%-BF16.gguf"
set "ABL_GGUF=%OUT_DIR%\%MODEL_NAME%-Abliterated-BF16.gguf"
set "QUANT_GGUF=%OUT_DIR%\%MODEL_NAME%-HosoHoso-%TARGET_BPW%bpw.gguf"
set "PACK_OUT=%OUT_DIR%\%MODEL_NAME%-HosoHoso-%TARGET_BPW%bpw.hosohoso"
if "%ABLITERATE%"=="direction" (
  set "COMPRESS_SRC=%ABL_GGUF%"
) else (
  set "COMPRESS_SRC=%BF16_GGUF%"
)

rem Resolve Python commands.
set "BASE_PY=python"
if exist ".venv\Scripts\python.exe" set "BASE_PY=.venv\Scripts\python.exe"
set "DL_CMD="
%BASE_PY% -c "import huggingface_hub" >nul 2>nul
if not errorlevel 1 set "DL_CMD=%BASE_PY%"
if not defined DL_CMD (
  where uv >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] huggingface_hub not found and uv is not on PATH.
    exit /b 1
  )
  set "DL_CMD=uv run --with huggingface-hub python"
)
set "CONVERT_CMD="
%BASE_PY% -c "import torch, transformers, mistral_common, safetensors, gguf" >nul 2>nul
if not errorlevel 1 set "CONVERT_CMD=%BASE_PY%"
if not defined CONVERT_CMD (
  where uv >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] Conversion needs torch, transformers, mistral-common, safetensors and gguf, or uv.
    exit /b 1
  )
  set "CONVERT_CMD=uv run --python 3.12 --with torch --with transformers --with mistral-common --with safetensors --with numpy --with gguf --with sentencepiece python"
)
set "COMPRESS_PY="
%BASE_PY% -c "import numpy" >nul 2>nul
if not errorlevel 1 set "COMPRESS_PY=%BASE_PY%"
if not defined COMPRESS_PY (
  where uv >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] auto_compress.py needs numpy, or uv.
    exit /b 1
  )
  set "COMPRESS_PY=uv run --with numpy python"
)

echo ============================================================================
echo HosoHoso NemoChonk-Nano-95B-A7B Pipeline
echo ============================================================================
echo   Repo input        : %REPO%
echo   Abliteration      : %ABLITERATE%
echo   Output dir        : %OUT_DIR%
echo   HF snapshot       : %HF_DIR%
echo   llama.cpp source  : %LLAMA_SRC%
echo   llama.cpp bin     : %LLAMA_DIR%
echo   BF16 GGUF         : %BF16_GGUF%
echo   Vision mmproj     : %MMPROJ_GGUF% ^(skip=%SKIP_VISION%^)
echo   Compress source   : %COMPRESS_SRC%
echo   Quant target bpw  : %TARGET_BPW%
echo   Quant output      : %QUANT_GGUF%
echo   Native pack       : %PACK_OUT%
echo   Imatrix           : %IMATRIX% ^(skip=%SKIP_IMATRIX%, chunks=%IMATRIX_CHUNKS%^)
echo ============================================================================

rem ---------------------------------------------------------------------------
rem Stage 1/6: HF checkpoint download
rem ---------------------------------------------------------------------------
echo.
echo [STAGE 1/6] Download Hugging Face checkpoint
if "%SKIP_DOWNLOAD%"=="1" (
  echo   [SKIP] --skip-download set.
  goto :stage2
)
if exist "%HF_DIR%\params.json" if not "%FORCE_DOWNLOAD%"=="1" (
  echo   [SKIP] HF snapshot already present: %HF_DIR%
  goto :stage2
)
if not exist "%HF_DIR%" mkdir "%HF_DIR%"
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %DL_CMD% -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id=..., local_dir=%HF_DIR%, force_download=%FORCE_DOWNLOAD%)"
  goto :stage2
)
if "%VERBOSE%"=="1" echo   [CMD] %DL_CMD% snapshot_download %REPO% -^> %HF_DIR%
%DL_CMD% -c "import sys; from huggingface_hub import snapshot_download; r=sys.argv[1].strip().rstrip('/').split('huggingface.co/')[-1]; snapshot_download(repo_id=r, local_dir=sys.argv[2], force_download=sys.argv[3]=='1')" "%REPO%" "%HF_DIR%" "%FORCE_DOWNLOAD%"
if errorlevel 1 (
  echo [ERROR] Stage 1 failed: HF snapshot download.
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem Stage 2/6: conversion to GGUF and mmproj
rem ---------------------------------------------------------------------------
:stage2
echo.
echo [STAGE 2/6] Convert checkpoint to GGUF and Pixtral mmproj
if "%SKIP_CONVERT%"=="1" (
  echo   [SKIP] --skip-convert set.
  goto :stage3
)
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %CONVERT_CMD% "%CONVERT_SCRIPT%" "%HF_DIR%" --outfile "%BF16_GGUF%" --outtype bf16 --mistral-format
  if not "%SKIP_VISION%"=="1" echo   [DRY-RUN] %CONVERT_CMD% "%CONVERT_SCRIPT%" "%HF_DIR%" --outfile "%MMPROJ_GGUF%" --outtype bf16 --mmproj --mistral-format
  goto :stage3
)
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if not exist "%HF_DIR%\params.json" if not exist "%HF_DIR%\config.json" (
  echo [ERROR] No HF checkpoint found in %HF_DIR%.
  exit /b 1
)
set "NEED_TEXT=0"
if not exist "%BF16_GGUF%" set "NEED_TEXT=1"
if "%FORCE_RERUN%"=="1" set "NEED_TEXT=1"
if "%NEED_TEXT%"=="0" (
  echo   [SKIP] BF16 GGUF exists: %BF16_GGUF%
) else (
  if "%VERBOSE%"=="1" echo   [CMD] convert text GGUF
  %CONVERT_CMD% "%CONVERT_SCRIPT%" "%HF_DIR%" --outfile "%BF16_GGUF%" --outtype bf16 --mistral-format
  if errorlevel 1 (
    echo [ERROR] Stage 2 failed: text GGUF conversion.
    exit /b 1
  )
)
set "NEED_MMPROJ=0"
if not exist "%MMPROJ_GGUF%" set "NEED_MMPROJ=1"
if "%FORCE_RERUN%"=="1" set "NEED_MMPROJ=1"
if "%SKIP_VISION%"=="1" (
  echo   [SKIP] Vision mmproj disabled ^(--skip-vision^).
) else if "%NEED_MMPROJ%"=="0" (
  echo   [SKIP] mmproj exists: %MMPROJ_GGUF%
) else (
  if "%VERBOSE%"=="1" echo   [CMD] convert mmproj GGUF
  %CONVERT_CMD% "%CONVERT_SCRIPT%" "%HF_DIR%" --outfile "%MMPROJ_GGUF%" --outtype bf16 --mmproj --mistral-format
  if errorlevel 1 (
    echo [ERROR] Stage 2 failed: mmproj conversion ^(vision^).
    exit /b 1
  )
)

rem ---------------------------------------------------------------------------
rem Stage 3/6: optional HosoNuke direction abliteration
rem ---------------------------------------------------------------------------
:stage3
echo.
echo [STAGE 3/6] Abliteration
if not "%ABLITERATE%"=="direction" (
  if "%ABLITERATE%"=="prebaked" (
    echo   [OK] Using prebaked abliterated source checkpoint: %REPO%
    echo        Vision encoder, MTP head and experts are preserved from the base checkpoint.
  ) else (
    echo   [SKIP] Abliteration disabled ^(--abliterate none^).
  )
  goto :stage4
)
if not exist "%ABL_DIR%" (
  echo [ERROR] Direction file not found: %ABL_DIR%
  exit /b 1
)
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %COMPRESS_PY% tools\HosoNuke\abliterate.py --model "%BF16_GGUF%" --out "%ABL_GGUF%" --direction "%ABL_DIR%" --layer %ABL_LAYER% --strength %ABL_STRENGTH% --force
  goto :stage4
)
if exist "%ABL_GGUF%" if not "%FORCE_RERUN%"=="1" (
  echo   [SKIP] Abliterated GGUF exists: %ABL_GGUF%
  goto :stage4
)
%COMPRESS_PY% tools\HosoNuke\abliterate.py --model "%BF16_GGUF%" --out "%ABL_GGUF%" --direction "%ABL_DIR%" --layer %ABL_LAYER% --strength %ABL_STRENGTH% --force
if errorlevel 1 (
  echo [ERROR] Stage 3 failed: abliterate.py. NemoChonk MXFP4 expert tensors cannot be edited by HosoNuke; use --abliterate prebaked for this checkpoint.
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem Stage 4/6: calibration and imatrix
rem ---------------------------------------------------------------------------
:stage4
echo.
echo [STAGE 4/6] Calibration and importance matrix
if "%CALIBRATION_AUTO%"=="1" if not exist "%CALIBRATION%" (
  echo   [INFO] Building calibration corpus from repository docs
  if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
  if exist README.md type README.md >> "%CALIBRATION%"
  if exist CONTRIBUTING.md type CONTRIBUTING.md >> "%CALIBRATION%"
  if exist docs for /r docs %%f in (*.md) do @type "%%f" >> "%CALIBRATION%" 2>nul
  if exist tools\HosoForge\hosoforge\examples\tiny\calibration.txt for /L %%i in (1,1,16) do @type tools\HosoForge\hosoforge\examples\tiny\calibration.txt >> "%CALIBRATION%" 2>nul
)
if not exist "%CALIBRATION%" (
  echo [ERROR] Calibration file not found: %CALIBRATION%
  exit /b 1
)
if "%SKIP_IMATRIX%"=="1" (
  echo   [SKIP] Importance matrix disabled ^(--skip-imatrix^).
  goto :stage5
)
if exist "%IMATRIX%" if not "%FORCE_RERUN%"=="1" (
  echo   [SKIP] Importance matrix exists: %IMATRIX%
  goto :stage5
)
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] "%LLAMA_DIR%\llama-imatrix.exe" -m "%COMPRESS_SRC%" -f "%CALIBRATION%" -o "%IMATRIX%" -dev none -ngl 0 -c 512 -b 512 -lzm auto --chunks %IMATRIX_CHUNKS% --no-ppl
  goto :stage5
)
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if "%VERBOSE%"=="1" echo   [CMD] llama-imatrix CPU-safe defaults
"%LLAMA_DIR%\llama-imatrix.exe" -m "%COMPRESS_SRC%" -f "%CALIBRATION%" -o "%IMATRIX%" -dev none -ngl 0 -c 512 -b 512 -lzm auto --chunks %IMATRIX_CHUNKS% --no-ppl
if errorlevel 1 (
  echo [ERROR] Stage 4 failed: llama-imatrix.exe. Re-run with --skip-imatrix or a smaller --imatrix-chunks.
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem Stage 5/6: compress and quantize
rem ---------------------------------------------------------------------------
:stage5
echo.
echo [STAGE 5/6] HosoHoso compression and quantization at %TARGET_BPW% bpw
if "%SKIP_COMPRESS%"=="1" (
  echo   [SKIP] --skip-compress set.
  goto :stage6
)
set "COMPRESS_ARGS=tools\HosoCompress\auto_compress.py --model "%COMPRESS_SRC%" --out "%QUANT_GGUF%" --llama-dir "%LLAMA_DIR%" --nemochonk --target-bpw %TARGET_BPW% --calibration "%CALIBRATION%" --skip-bench"
if not "%SKIP_IMATRIX%"=="1" set "COMPRESS_ARGS=%COMPRESS_ARGS% --imatrix "%IMATRIX%" --imatrix-sensitivity"
if "%ALLOC_SEARCH%"=="1" set "COMPRESS_ARGS=%COMPRESS_ARGS% --alloc-search"
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %COMPRESS_PY% %COMPRESS_ARGS%
  goto :stage6
)
if exist "%QUANT_GGUF%" if not "%FORCE_RERUN%"=="1" (
  echo   [SKIP] Quantized GGUF exists: %QUANT_GGUF%
  goto :stage6
)
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if "%VERBOSE%"=="1" echo   [CMD] %COMPRESS_PY% auto_compress.py
%COMPRESS_PY% %COMPRESS_ARGS%
if errorlevel 1 (
  echo [ERROR] Stage 5 failed: auto_compress.py.
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem Stage 6/6: native pack, keep mmproj beside GGUF for vision
rem ---------------------------------------------------------------------------
:stage6
echo.
echo [STAGE 6/6] Pack .hosohoso and finalize vision assets
if "%SKIP_PACK%"=="1" (
  echo   [SKIP] --skip-pack set.
  goto :summary
)
set PACK_MMPROJ=
if not "%SKIP_VISION%"=="1" (
  if not exist "%MMPROJ_GGUF%" if not "%DRY_RUN%"=="1" (
    echo [ERROR] Stage 6 needs the vision projector: %MMPROJ_GGUF%
    exit /b 1
  )
  set PACK_MMPROJ=--mmproj "%MMPROJ_GGUF%"
)
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %COMPRESS_PY% tools\HosoBuild\nemochonk_pack.py --gguf "%QUANT_GGUF%" --out "%PACK_OUT%" --name "%MODEL_NAME%" %PACK_MMPROJ% --force
  echo   [DRY-RUN] write vision config "%CONFIG_OUT%" ^(GGUF backend + mmproj^)
  goto :summary
)
set "NEED_PACK=0"
if not exist "%PACK_OUT%" set "NEED_PACK=1"
if "%FORCE_RERUN%"=="1" set "NEED_PACK=1"
if "%NEED_PACK%"=="0" (
  echo   [SKIP] Native pack exists: %PACK_OUT%
) else (
  if not exist "%QUANT_GGUF%" (
    echo [ERROR] Quantized GGUF not found: %QUANT_GGUF%
    exit /b 1
  )
  if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
  if "%VERBOSE%"=="1" echo   [CMD] nemochonk_pack.py
  %COMPRESS_PY% tools\HosoBuild\nemochonk_pack.py --gguf "%QUANT_GGUF%" --out "%PACK_OUT%" --name "%MODEL_NAME%" %PACK_MMPROJ% --force
  if errorlevel 1 (
    echo [ERROR] Stage 6 failed: nemochonk_pack.py.
    exit /b 1
  )
)
if exist "%MMPROJ_GGUF%" (
  echo   [OK] Vision projector kept beside final GGUF: %MMPROJ_GGUF%
) else if not "%SKIP_VISION%"=="1" (
  echo   [WARN] mmproj not found: %MMPROJ_GGUF%
)
(
  echo {
  echo   "version": 2,
  echo   "server": {"host": "127.0.0.1", "port": 8099},
  echo   "engine": {"max-context": 8192, "kv": "int8"},
  echo   "models": [
  echo     {
  echo       "model": "%MODEL_NAME%-HosoHoso-%TARGET_BPW%bpw.gguf",
  echo       "alias": "%MODEL_NAME%-HosoHoso",
  echo       "vision": "dynamic",
  echo       "reasoning-effort": "high",
  echo       "temperature": 0.2,
  echo       "top-p": 0.95,
  echo       "min-p": 0.05,
  echo       "top-k": 40,
  echo       "repetition-penalty": 1.05,
  echo       "fit-max-tokens": true
  echo     }
  echo   ]
  echo }
) > "%CONFIG_OUT%"
if errorlevel 1 (
  echo [ERROR] Stage 6 failed: cannot write vision config %CONFIG_OUT%.
  exit /b 1
)
echo   [OK] Vision config written: %CONFIG_OUT%

:summary
echo.
echo ============================================================================
echo Pipeline complete
echo ============================================================================
echo   Final GGUF (vision-capable with mmproj): %QUANT_GGUF%
echo   Vision mmproj                          : %MMPROJ_GGUF%
echo   Vision server config                   : %CONFIG_OUT%
echo   Native .hosohoso pack                  : %PACK_OUT%
echo   Start vision server                    : python -m server.server --config "%CONFIG_OUT%"
echo   Notes:
echo   - No NemoChonk MergeKit recipe was found; MergeKit stage skipped.
echo   - Basalt .basalt package is not consumed directly; source is HF consolidated checkpoint.
echo   - Prebaked abliterated source preserves base vision encoder, MTP and MXFP4 experts.
echo   - Vision is served by the GGUF backend + mmproj; the .hosohoso pack embeds the projector section.
echo   - Target bpw %TARGET_BPW% with --nemochonk safeguards; validate quality before lowering below 4 bpw.
exit /b 0
