@echo off
rem HosoHoso full Qwen4-35B-A3B pipeline launcher (Windows).
rem
rem Stages:
rem   1/7  Download HF base checkpoint (huggingface_hub.snapshot_download)
rem   2/7  Optional Oathburn uncensoring (oathburn_stage.py, when --uncensor oathburn)
rem   3/7  QLoRA fine-tune + merged BF16 HF export (train_knowledge.py)
rem   4/7  Optional MergeKit base+FT merge (mergekit_stage.py, when --merge is set; default: dare_ties) + convert to BF16 GGUF (convert_hf_to_gguf.py)
rem   5/7  Direction abliteration (abliterate.py) + calibration.txt + imatrix (CPU or GPU offload)
rem   6/7  Compress & quantize GGUF (auto_compress.py)
rem   7/7  Convert quantized GGUF to .hosohoso pack (tools\HosoBuild\convert.py)
rem
rem Every CLI flag also accepts an environment variable override (shown in brackets):
rem   --repo REPO [REPO]                         HF repo ID or URL (default: Qwen/Qwen4-35B-A3B)
rem   --out-dir DIR [OUT_DIR]                    Pipeline output root (default: out\qwen4-35b-a3b-full)
rem   (Stages 3-6 pack .hosohoso files under %OUT_DIR%\packs\ before Stage 7 writes the final .hosohoso; Stage 1 packing is opt-in via --pack-stage1.)
rem   --hf-dir DIR [HF_DIR]                      HF base snapshot dir (default: %OUT_DIR%\hf-base)
rem   --force-download [FORCE_DOWNLOAD=1]        Re-download even if snapshot files exist
rem   --force-rerun [FORCE_RERUN=1]              Rerun Stage 4-7 outputs even when their saved params match
rem   --preset NAME [PRESET]                     Benchmark preset under data\benchmarks\finetune\ (default: general)
rem   --train-file PATH [TRAIN_FILE]             Override preset train.jsonl
rem   --val-file PATH [VAL_FILE]                 Override preset val.jsonl
rem   --max-steps N [MAX_STEPS]                  QLoRA max-step ceiling; stops early on overfit (default: 40)
rem   --seq-len N [SEQ_LEN]                      QLoRA sequence length (default: 1024)
rem   --lr RATE [LR]                             Learning rate (default: 2e-4)
rem   --warmup-ratio F [WARMUP_RATIO]            LR warmup ratio (default: 0.05)
rem   --early-stopping-patience N [EARLY_STOPPING] Stop after N evals without improvement, save best (default: 2)
rem   --no-stall [NO_STALL=1]                    Stop on stalled or divergent loss and save best (default: 1)
rem   --packing / --no-packing [PACKING]         Pack short records into seq-len chunks (default: 1)
rem   --optim NAME [OPTIM]                       auto^|paged_adamw_8bit^|adamw_8bit^|adamw_torch_fused (default: auto)
rem   --max-grad-norm F [MAX_GRAD_NORM]          Gradient clipping norm (default: 0.5)
rem   --lr-scheduler-type T [LR_SCHEDULER]       LR scheduler type (default: cosine)
rem   --grad-accum N [GRAD_ACCUM]                Gradient accumulation steps (default: 8)
rem   --lora-r N [LORA_R]                        LoRA rank (default: 16)
rem   --lora-alpha N [LORA_ALPHA]                LoRA alpha (default: 32)
rem   --lora-dropout F [LORA_DROPOUT]            LoRA dropout (default: 0.1)
rem   --offload-experts N [OFFLOAD_EXPERTS]      CPU-offloaded expert layers (default: auto for qwen4_moe, or pass int)
rem   --resume-from-checkpoint P [RESUME_CKPT]   Resume QLoRA training from checkpoint dir (or auto)
rem   --pack-stage1 [PACK_STAGE1=1]              Pack Stage 1 HF base checkpoint to .hosohoso (skipped by default)
rem   --pack-intermediates [PACK_INTERMEDIATES=1] Pack intermediate Stage 4/5/6 .hosohoso files (skipped by default)
rem   --uncensor oathburn [UNCENSOR]             Run Oathburn before fine-tuning (default: off)
rem   --oathburn-trials N [OATHBURN_TRIALS]      Oathburn trials (default: 20)
rem   --oathburn-time-limit S [OATHBURN_TIME_LIMIT] Optional Oathburn time limit (seconds)
rem   --oathburn-quantization Q [OATHBURN_QUANT] none^|bnb_4bit (default: bnb_4bit)
rem   --oathburn-dir DIR [OATHBURN_DIR]          Oathburn output dir (default: %OUT_DIR%\hf-oathburn)
rem   --oathburn-force [OATHBURN_FORCE=1]        Rerun Oathburn even if output exists
rem   --abliterate-direction PATH [ABL_DIR]      Refusal direction .npy/.npz (default: data\abliteration\qwen4_refusal_dirs.npy)
rem   --abliterate-layer N [ABL_LAYER]           Refusal direction layer (default: 16)
rem   --abliterate-strength F [ABL_STRENGTH]     Abliteration strength (default: 1.5)
rem   --no-abliterate [NO_ABLITERATE=1]          Disable direction-based abliteration
rem   --merge METHOD [MERGE_METHOD]              Merge base + FT via MergeKit before GGUF export (dare_ties^|dare_linear^|ties^|della^|della_linear^|slerp^|linear^|task_arithmetic)
rem   --merge-weight F [MERGE_WEIGHT]            FT blend weight in [0, 1] (default: 0.5)
rem   --merge-density F [MERGE_DENSITY]          Task-vector density for DARE/TIES/DELLA (default: 0.5)
rem   --merge-dir DIR [MERGE_DIR]                Merged HF checkpoint dir (default: %OUT_DIR%\hf-merged)
rem   --merge-force [MERGE_FORCE=1]              Rerun MergeKit even if matching output exists
rem   --llama-dir DIR [LLAMA_DIR]                llama.cpp bin dir (default: llama.cpp\build\bin)
rem   --convert-script PATH [CONVERT_SCRIPT]     convert_hf_to_gguf.py path (default: llama.cpp\convert_hf_to_gguf.py)
rem   --calibration PATH [CALIBRATION]           Calibration text file (default: %OUT_DIR%\calibration.txt)
rem   --imatrix PATH [IMATRIX]                   Importance matrix output path (default: %OUT_DIR%\qwen4-imatrix.gguf)
rem   --imatrix-ngl N [IMATRIX_NGL]              GPU layers for llama-imatrix: int^|auto (default: 0; CPU avoids the Qwen4 CUDA/CPU split crash; auto tries GPU offload)
rem   --imatrix-chunks N [IMATRIX_CHUNKS]        Max calibration chunks for llama-imatrix (default: 40; 0 or -1 = all)
rem   --imatrix-no-ppl [IMATRIX_NO_PPL=1]        Pass --no-ppl to llama-imatrix (default: 1, skips perplexity tracking overhead)
rem   --imatrix-ppl [IMATRIX_NO_PPL=0]           Enable perplexity tracking during llama-imatrix
rem   --skip-imatrix [SKIP_IMATRIX=1]            Skip generating an importance matrix
rem   --reuse-imatrix [REUSE_IMATRIX=1]          Reuse an existing importance matrix when its params sidecar is missing or differs
rem   (Calibration and imatrix outputs keep a .params.json sidecar; a missing or changed sidecar regenerates the file once.)
rem   --quant-preset P [QUANT_PRESET]            balanced^|quality_4bit^|speed^|asymmetric^|auto (default: balanced)
rem   --target-bpw F [TARGET_BPW]                Target bpw for balanced/auto/speed/asymmetric (default: 4.0)
rem   --target-bpw-range MIN,MAX [TARGET_BPW_RANGE] Total bpw guardrail for balanced (default: 3.5,4.5)
rem   --skip-bench [SKIP_BENCH=1]                Pass --skip-bench to auto_compress.py
rem   --sections-from PATH [SECTIONS_FROM]       Base .hosohoso pack for tokenizer/drafter/vision sections
rem   --pack-out PATH [PACK_OUT]                 Output .hosohoso pack path
rem   --pack-name NAME [PACK_NAME]               Output .hosohoso pack name
rem   --skip-download [SKIP_DOWNLOAD=1]          Skip Stage 1
rem   --skip-train [SKIP_TRAIN=1]                Skip Stage 3
rem   --skip-convert-gguf [SKIP_CONVERT_GGUF=1]  Skip Stage 4
rem   --skip-compress [SKIP_COMPRESS=1]          Skip Stage 6
rem   --skip-pack [SKIP_PACK=1]                  Skip Stage 7
rem   --dry-run [DRY_RUN=1]                      Print resolved paths, checks, and commands only
rem   --verbose [VERBOSE=1]                      Log resolved commands, interpreters, and training details (default: on)
rem   --no-verbose [VERBOSE=0]                   Disable verbose command logging
rem   -h, --help                                 Show this help and exit
rem
rem Additional environment variable:
rem   PY_TRAIN                                   Explicit Python executable/command for CUDA training & GGUF export
rem
setlocal EnableExtensions
if not "%~1"=="" goto :qwen4_pipeline_cli

rem Command-line only: Explorer double-click starts cmd with /c and this path.
echo "%cmdcmdline%" | "%SystemRoot%\System32\findstr.exe" /i /c:"/c" >nul
if errorlevel 1 goto :qwen4_pipeline_cli
echo "%cmdcmdline%" | "%SystemRoot%\System32\findstr.exe" /i /c:"%~nx0" >nul
if errorlevel 1 goto :qwen4_pipeline_cli
echo.
echo   ##############################################################
echo   #                                                            #
echo   #   WARNING: RUN THIS LAUNCHER FROM A COMMAND LINE ONLY      #
echo   #                                                            #
echo   #   Double-clicking does not run it.                         #
echo   #   Open Command Prompt (cmd) at the repository root and      #
echo   #   and run:                                                 #
echo   #                                                            #
echo   ##############################################################
echo.
echo       pipelines\%~nx0
echo.
pause
exit /b 1

:qwen4_pipeline_cli
if not defined CUDA_PATH (
  for /f "delims=" %%i in ('dir /b /o-n "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*" 2^>nul') do (
    if not defined CUDA_PATH if exist "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%i\bin\nvcc.exe" set "CUDA_PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%i"
  )
)
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
set "PYTHONUNBUFFERED=1"
cd /d "%~dp0.."

rem ---------------------------------------------------------------------------
rem Defaults (environment variables override defaults; CLI flags override both)
rem ---------------------------------------------------------------------------
if not defined REPO set "REPO=Qwen/Qwen4-35B-A3B"
if not defined OUT_DIR set "OUT_DIR=out\qwen4-35b-a3b-full"
if not defined FORCE_DOWNLOAD set "FORCE_DOWNLOAD=0"
if not defined FORCE_RERUN set "FORCE_RERUN=0"
if not defined PACK_STAGE1 set "PACK_STAGE1=0"
if not defined PACK_INTERMEDIATES set "PACK_INTERMEDIATES=0"
if not defined PRESET set "PRESET=general"
if not defined MAX_STEPS set "MAX_STEPS=40"
if not defined SEQ_LEN set "SEQ_LEN=1024"
if not defined LR set "LR=2e-4"
if not defined WARMUP_RATIO set "WARMUP_RATIO=0.05"
if not defined EARLY_STOPPING set "EARLY_STOPPING=2"
if not defined NO_STALL set "NO_STALL=1"
if not defined PACKING set "PACKING=1"
if not defined OPTIM set "OPTIM=auto"
if not defined MAX_GRAD_NORM set "MAX_GRAD_NORM=0.5"
if not defined LR_SCHEDULER set "LR_SCHEDULER=cosine"
if not defined GRAD_ACCUM set "GRAD_ACCUM=8"
if not defined LORA_R set "LORA_R=16"
if not defined LORA_ALPHA set "LORA_ALPHA=32"
if not defined LORA_DROPOUT set "LORA_DROPOUT=0.1"
if not defined OATHBURN_TRIALS set "OATHBURN_TRIALS=20"
if not defined OATHBURN_QUANT set "OATHBURN_QUANT=bnb_4bit"
if not defined OATHBURN_FORCE set "OATHBURN_FORCE=0"
if not defined ABL_DIR set "ABL_DIR=data\abliteration\qwen4_refusal_dirs.npy"
if not defined ABL_LAYER set "ABL_LAYER=16"
if not defined ABL_STRENGTH set "ABL_STRENGTH=1.5"
if not defined NO_ABLITERATE set "NO_ABLITERATE=0"
if not defined MERGE_METHOD set "MERGE_METHOD="
if not defined MERGE_WEIGHT set "MERGE_WEIGHT=0.5"
if not defined MERGE_DENSITY set "MERGE_DENSITY=0.5"
if not defined MERGE_FORCE set "MERGE_FORCE=0"
if not defined IMATRIX_NGL set "IMATRIX_NGL=0"
if not defined IMATRIX_CHUNKS set "IMATRIX_CHUNKS=40"
if not defined IMATRIX_NO_PPL set "IMATRIX_NO_PPL=1"
if not defined SKIP_IMATRIX set "SKIP_IMATRIX=0"
if not defined REUSE_IMATRIX set "REUSE_IMATRIX=0"
if not defined QUANT_PRESET set "QUANT_PRESET=balanced"
if not defined TARGET_BPW set "TARGET_BPW=4.0"
if not defined TARGET_BPW_RANGE set "TARGET_BPW_RANGE=3.5,4.5"
if not defined SKIP_BENCH set "SKIP_BENCH=0"
if not defined PACK_OUT set "PACK_OUT=models\Qwen4-35B-A3B-FT-Abliterated-balanced.hosohoso"
if not defined PACK_NAME set "PACK_NAME=Qwen4-35B-A3B-FT-Abliterated-balanced"
if not defined SKIP_DOWNLOAD set "SKIP_DOWNLOAD=0"
if not defined SKIP_TRAIN set "SKIP_TRAIN=0"
if not defined SKIP_CONVERT_GGUF set "SKIP_CONVERT_GGUF=0"
if not defined SKIP_COMPRESS set "SKIP_COMPRESS=0"
if not defined SKIP_PACK set "SKIP_PACK=0"
if not defined DRY_RUN set "DRY_RUN=0"
if not defined VERBOSE set "VERBOSE=1"

rem ---------------------------------------------------------------------------
rem CLI argument parsing
rem ---------------------------------------------------------------------------
:parse_args
if "%~1"=="" goto :args_done
if "%~1"=="-h" goto :show_help
if "%~1"=="--help" goto :show_help
if "%~1"=="--repo" (call :set_opt REPO "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--out-dir" (call :set_opt OUT_DIR "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--hf-dir" (call :set_opt HF_DIR "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--force-download" set "FORCE_DOWNLOAD=1" & shift & goto :parse_args
if "%~1"=="--force-rerun" set "FORCE_RERUN=1" & shift & goto :parse_args
if "%~1"=="--pack-stage1" set "PACK_STAGE1=1" & shift & goto :parse_args
if "%~1"=="--pack-intermediates" set "PACK_INTERMEDIATES=1" & shift & goto :parse_args
if "%~1"=="--preset" (call :set_opt PRESET "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--train-file" (call :set_opt TRAIN_FILE "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--val-file" (call :set_opt VAL_FILE "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--max-steps" (call :set_opt MAX_STEPS "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--seq-len" (call :set_opt SEQ_LEN "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--lr" (call :set_opt LR "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--warmup-ratio" (call :set_opt WARMUP_RATIO "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--early-stopping-patience" (call :set_opt EARLY_STOPPING "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--no-stall" set "NO_STALL=1" & shift & goto :parse_args
if "%~1"=="--packing" set "PACKING=1" & shift & goto :parse_args
if "%~1"=="--no-packing" set "PACKING=0" & shift & goto :parse_args
if "%~1"=="--optim" (call :set_opt OPTIM "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--max-grad-norm" (call :set_opt MAX_GRAD_NORM "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--lr-scheduler-type" (call :set_opt LR_SCHEDULER "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--grad-accum" (call :set_opt GRAD_ACCUM "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--lora-r" (call :set_opt LORA_R "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--lora-alpha" (call :set_opt LORA_ALPHA "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--lora-dropout" (call :set_opt LORA_DROPOUT "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--offload-experts" (call :set_opt OFFLOAD_EXPERTS "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--resume-from-checkpoint" (call :set_opt RESUME_CKPT "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--uncensor" (call :set_opt UNCENSOR "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--oathburn-trials" (call :set_opt OATHBURN_TRIALS "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--oathburn-time-limit" (call :set_opt OATHBURN_TIME_LIMIT "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--oathburn-quantization" (call :set_opt OATHBURN_QUANT "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--oathburn-dir" (call :set_opt OATHBURN_DIR "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--oathburn-force" set "OATHBURN_FORCE=1" & shift & goto :parse_args
if "%~1"=="--abliterate-direction" (call :set_opt ABL_DIR "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--abliterate-layer" (call :set_opt ABL_LAYER "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--abliterate-strength" (call :set_opt ABL_STRENGTH "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--no-abliterate" set "NO_ABLITERATE=1" & shift & goto :parse_args
if "%~1"=="--merge" (call :set_opt MERGE_METHOD "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--merge-weight" (call :set_opt MERGE_WEIGHT "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--merge-density" (call :set_opt MERGE_DENSITY "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--merge-dir" (call :set_opt MERGE_DIR "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--merge-force" set "MERGE_FORCE=1" & shift & goto :parse_args
if "%~1"=="--llama-dir" (call :set_opt LLAMA_DIR "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--convert-script" (call :set_opt CONVERT_SCRIPT "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--calibration" (call :set_opt CALIBRATION "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--imatrix" (call :set_opt IMATRIX "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--imatrix-ngl" (call :set_opt IMATRIX_NGL "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--imatrix-chunks" (call :set_opt IMATRIX_CHUNKS "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--imatrix-no-ppl" set "IMATRIX_NO_PPL=1" & shift & goto :parse_args
if "%~1"=="--imatrix-ppl" set "IMATRIX_NO_PPL=0" & shift & goto :parse_args
if "%~1"=="--skip-imatrix" set "SKIP_IMATRIX=1" & shift & goto :parse_args
if "%~1"=="--reuse-imatrix" set "REUSE_IMATRIX=1" & shift & goto :parse_args
if "%~1"=="--quant-preset" (call :set_opt QUANT_PRESET "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--target-bpw" (call :set_opt TARGET_BPW "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--target-bpw-range" (call :set_opt TARGET_BPW_RANGE "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--skip-bench" set "SKIP_BENCH=1" & shift & goto :parse_args
if "%~1"=="--sections-from" (call :set_opt SECTIONS_FROM "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--pack-out" (call :set_opt PACK_OUT "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--pack-name" (call :set_opt PACK_NAME "%~1" "%~2" || exit /b 1) & shift & shift & goto :parse_args
if "%~1"=="--skip-download" set "SKIP_DOWNLOAD=1" & shift & goto :parse_args
if "%~1"=="--skip-train" set "SKIP_TRAIN=1" & shift & goto :parse_args
if "%~1"=="--skip-convert-gguf" set "SKIP_CONVERT_GGUF=1" & shift & goto :parse_args
if "%~1"=="--skip-compress" set "SKIP_COMPRESS=1" & shift & goto :parse_args
if "%~1"=="--skip-pack" set "SKIP_PACK=1" & shift & goto :parse_args
if "%~1"=="--dry-run" set "DRY_RUN=1" & shift & goto :parse_args
if "%~1"=="--verbose" set "VERBOSE=1" & shift & goto :parse_args
if "%~1"=="--no-verbose" set "VERBOSE=0" & shift & goto :parse_args
echo [ERROR] Unknown flag: %~1
echo Run "%~nx0 --help" for usage.
exit /b 1

:set_opt
if "%~3"=="" (
  echo [ERROR] Flag %~2 requires a value.
  exit /b 1
)
set "%~1=%~3"
exit /b 0

:args_done
rem ---------------------------------------------------------------------------
rem Derived defaults and validation
rem ---------------------------------------------------------------------------
set "REPO_ID=%REPO%"
set "REPO_ID=%REPO_ID:https://huggingface.co/=%"
set "REPO_ID=%REPO_ID:http://huggingface.co/=%"
:strip_repo_slash
if "%REPO_ID:~-1%"=="/" (
  set "REPO_ID=%REPO_ID:~0,-1%"
  goto :strip_repo_slash
)
if "%REPO_ID%"=="" (
  echo [ERROR] --repo must not be empty.
  exit /b 1
)

if not defined HF_DIR (
  if exist "temp\localai-rerun\hf\Qwen4-35B-A3B\config.json" if exist "temp\localai-rerun\hf\Qwen4-35B-A3B\model.safetensors.index.json" (
    set "HF_DIR=temp\localai-rerun\hf\Qwen4-35B-A3B"
  ) else (
    set "HF_DIR=%OUT_DIR%\hf-base"
  )
)
if not defined OATHBURN_DIR set "OATHBURN_DIR=%OUT_DIR%\hf-oathburn"
if not defined MERGE_DIR set "MERGE_DIR=%OUT_DIR%\hf-merged"
if not defined TRAIN_FILE set "TRAIN_FILE=data\benchmarks\finetune\%PRESET%\train.jsonl"
if not defined VAL_FILE set "VAL_FILE=data\benchmarks\finetune\%PRESET%\val.jsonl"
if not defined CALIBRATION set "CALIBRATION=%OUT_DIR%\calibration.txt"
if not defined IMATRIX set "IMATRIX=%OUT_DIR%\qwen4-imatrix.gguf"
if not defined CONVERT_SCRIPT (
  if exist "llama.cpp\convert_hf_to_gguf.py" (
    set "CONVERT_SCRIPT=llama.cpp\convert_hf_to_gguf.py"
  ) else if exist "temp\localai-rerun\llama.cpp-build-src\convert_hf_to_gguf.py" (
    set "CONVERT_SCRIPT=temp\localai-rerun\llama.cpp-build-src\convert_hf_to_gguf.py"
  ) else if exist "temp\localai-rerun\llama.cpp-src\convert_hf_to_gguf.py" (
    set "CONVERT_SCRIPT=temp\localai-rerun\llama.cpp-src\convert_hf_to_gguf.py"
  ) else (
    set "CONVERT_SCRIPT=llama.cpp\convert_hf_to_gguf.py"
  )
)
if not defined LLAMA_DIR (
  if exist "llama.cpp\build\bin\llama-quantize.exe" (
    set "LLAMA_DIR=llama.cpp\build\bin"
  ) else if exist "temp\localai-rerun\llama.cpp-build-src\build\bin\llama-quantize.exe" (
    set "LLAMA_DIR=temp\localai-rerun\llama.cpp-build-src\build\bin"
  ) else if exist "bin\llama\llama-quantize.exe" (
    set "LLAMA_DIR=bin\llama"
  ) else (
    set "LLAMA_DIR=llama.cpp\build\bin"
  )
)

if defined UNCENSOR (
  if /i not "%UNCENSOR%"=="oathburn" (
    echo [ERROR] Unsupported --uncensor value: %UNCENSOR% ^(expected: oathburn^)
    exit /b 1
  )
)
if /i not "%OATHBURN_QUANT%"=="none" if /i not "%OATHBURN_QUANT%"=="bnb_4bit" (
  echo [ERROR] Unsupported --oathburn-quantization value: %OATHBURN_QUANT% ^(expected: none or bnb_4bit^)
  exit /b 1
)
set "PRESET_OK=0"
if /i "%QUANT_PRESET%"=="balanced" set "PRESET_OK=1"
if /i "%QUANT_PRESET%"=="quality_4bit" set "PRESET_OK=1"
if /i "%QUANT_PRESET%"=="speed" set "PRESET_OK=1"
if /i "%QUANT_PRESET%"=="asymmetric" set "PRESET_OK=1"
if /i "%QUANT_PRESET%"=="auto" set "PRESET_OK=1"
if "%PRESET_OK%"=="0" (
  echo [ERROR] Unsupported --quant-preset value: %QUANT_PRESET% ^(expected: balanced, quality_4bit, speed, asymmetric, or auto^)
  exit /b 1
)

if "%SKIP_IMATRIX%"=="1" if /i "%QUANT_PRESET%"=="speed" (
  echo [ERROR] --quant-preset speed requires an imatrix; remove --skip-imatrix or choose --quant-preset quality_4bit.
  exit /b 1
)

call :resolve_imatrix_args

if not defined MERGE_METHOD goto :merge_method_ok
set "MERGE_OK=0"
if /i "%MERGE_METHOD%"=="dare_ties" set "MERGE_OK=1"
if /i "%MERGE_METHOD%"=="dare_linear" set "MERGE_OK=1"
if /i "%MERGE_METHOD%"=="ties" set "MERGE_OK=1"
if /i "%MERGE_METHOD%"=="della" set "MERGE_OK=1"
if /i "%MERGE_METHOD%"=="della_linear" set "MERGE_OK=1"
if /i "%MERGE_METHOD%"=="slerp" set "MERGE_OK=1"
if /i "%MERGE_METHOD%"=="linear" set "MERGE_OK=1"
if /i "%MERGE_METHOD%"=="task_arithmetic" set "MERGE_OK=1"
if "%MERGE_OK%"=="0" goto :bad_merge_method
goto :merge_method_ok
:bad_merge_method
echo [ERROR] Unsupported --merge value: %MERGE_METHOD% ^(expected: dare_ties, dare_linear, ties, della, della_linear, slerp, linear, or task_arithmetic^)
exit /b 1
:merge_method_ok

set "ADAPTER_DIR=%OUT_DIR%\adapter"
set "MERGED_DIR=%OUT_DIR%\merged"
set "EXPORT_HF_DIR=%MERGED_DIR%"
if defined MERGE_METHOD set "EXPORT_HF_DIR=%MERGE_DIR%"
set "BF16_GGUF=%OUT_DIR%\Qwen4-35B-A3B-FT-BF16.gguf"
set "ABL_GGUF=%OUT_DIR%\Qwen4-35B-A3B-FT-Abliterated-BF16.gguf"
set "STAGE_PACK_DIR=%OUT_DIR%\packs"
set "STAGE1_PACK=%STAGE_PACK_DIR%\stage1-base.hosohoso"
set "STAGE2_PACK=%STAGE_PACK_DIR%\stage2-oathburn.hosohoso"
set "STAGE3_PACK=%STAGE_PACK_DIR%\stage3-merged.hosohoso"
set "STAGE4_PACK=%STAGE_PACK_DIR%\stage4-bf16.hosohoso"
set "STAGE5_PACK=%STAGE_PACK_DIR%\stage5-abliterated.hosohoso"
set "STAGE6_PACK=%STAGE_PACK_DIR%\stage6-quantized.hosohoso"
if not defined PACK_FORMAT set "PACK_FORMAT=hosohoso"

if "%NO_ABLITERATE%"=="0" (
  set "ABL_TAG=-Abliterated"
  set "COMPRESS_SRC=%ABL_GGUF%"
) else (
  set "ABL_TAG="
  set "COMPRESS_SRC=%BF16_GGUF%"
)

if /i "%QUANT_PRESET%"=="balanced" (
  set "QUANT_TAG=balanced"
  set "QUANT_FLAGS=--alloc-search --imatrix-sensitivity --safeguards --target-bpw %TARGET_BPW% --target-bpw-range %TARGET_BPW_RANGE% --mtp-draft"
) else if /i "%QUANT_PRESET%"=="quality_4bit" (
  set "QUANT_TAG=4bit"
  set "QUANT_FLAGS=--quality-4bit"
) else if /i "%QUANT_PRESET%"=="speed" (
  set "QUANT_TAG=speed"
  set "QUANT_FLAGS=--speed --target-bpw %TARGET_BPW% --imatrix-sensitivity"
) else if /i "%QUANT_PRESET%"=="asymmetric" (
  set "QUANT_TAG=asymmetric"
  set "QUANT_FLAGS=--asymmetric --target-bpw %TARGET_BPW%"
) else (
  set "QUANT_TAG=auto"
  set "QUANT_FLAGS=--target-bpw %TARGET_BPW%"
)

set "QUANT_GGUF=%OUT_DIR%\Qwen4-35B-A3B-FT%ABL_TAG%-%QUANT_TAG%.gguf"

if /i "%UNCENSOR%"=="oathburn" (
  set "TRAIN_MODEL=%OATHBURN_DIR%"
) else (
  set "TRAIN_MODEL=%HF_DIR%"
)

set "PACK_SECTIONS=%SECTIONS_FROM%"
if not defined PACK_SECTIONS (
  if exist "models\Qwen4-35B-A3B-NVFP4.hosohoso" set "PACK_SECTIONS=models\Qwen4-35B-A3B-NVFP4.hosohoso"
)
if not defined PACK_SECTIONS if exist "%STAGE3_PACK%" set "PACK_SECTIONS=%STAGE3_PACK%"
if not defined PACK_SECTIONS if exist "%STAGE4_PACK%" set "PACK_SECTIONS=%STAGE4_PACK%"
if not defined PACK_SECTIONS if exist "%STAGE5_PACK%" set "PACK_SECTIONS=%STAGE5_PACK%"
if not defined PACK_SECTIONS if exist "%STAGE6_PACK%" set "PACK_SECTIONS=%STAGE6_PACK%"

rem ---------------------------------------------------------------------------
rem Tool and interpreter resolution
rem ---------------------------------------------------------------------------
set "UV_EXE="
for /f "delims=" %%i in ('where uv 2^>nul') do if not defined UV_EXE set "UV_EXE=%%i"

call :find_base_python
if errorlevel 1 (
  if "%DRY_RUN%"=="1" (
    echo [WARN] No Python 3.12+ interpreter found ^(.venv, py -3, python, or uv^).
  ) else (
    exit /b 1
  )
)

if "%SKIP_DOWNLOAD%"=="0" call :select_hf_py
if "%SKIP_TRAIN%"=="0" call :select_train_py || exit /b 1
if "%SKIP_CONVERT_GGUF%"=="0" call :select_convert_py || exit /b 1
if "%NO_ABLITERATE%"=="0" call :select_abliterate_py || exit /b 1
if "%SKIP_COMPRESS%"=="0" call :select_compress_py || exit /b 1
if defined MERGE_METHOD call :select_mergekit_py || exit /b 1

echo ============================================================================
echo HosoHoso Qwen4-35B-A3B Full Pipeline
echo ============================================================================
echo   Repo input       : %REPO%
echo   Repo ID          : %REPO_ID%
echo   Output dir       : %OUT_DIR%
echo   HF base dir      : %HF_DIR%
echo   Preset           : %PRESET%
echo   QLoRA stops      : max-steps=%MAX_STEPS%, patience=%EARLY_STOPPING% evals, no-stall=%NO_STALL%
echo   QLoRA train      : lr=%LR%, packing=%PACKING%, optim=%OPTIM%, max-grad-norm=%MAX_GRAD_NORM%
echo   Train JSONL      : %TRAIN_FILE%
echo   Val JSONL        : %VAL_FILE%
echo   Uncensor         : %UNCENSOR% ^(blank = off^)
echo   MergeKit         : %MERGE_METHOD% ^(blank = off, weight=%MERGE_WEIGHT%, density=%MERGE_DENSITY%, dir=%MERGE_DIR%^)
echo   Abliterate       : layer=%ABL_LAYER% strength=%ABL_STRENGTH% dir=%ABL_DIR% ^(disabled=%NO_ABLITERATE%^)
echo   llama.cpp dir    : %LLAMA_DIR%
echo   Convert script   : %CONVERT_SCRIPT%
echo   Calibration      : %CALIBRATION%
echo   Imatrix          : %IMATRIX% ^(skip=%SKIP_IMATRIX%, ngl=%IMATRIX_NGL_EFF% [%IMATRIX_NGL%], chunks=%IMATRIX_CHUNKS%, no-ppl=%IMATRIX_NO_PPL%^)
if defined IMATRIX_BACKEND echo   Imatrix backend  : %IMATRIX_BACKEND%
echo   Quant preset     : %QUANT_PRESET% ^(target-bpw=%TARGET_BPW%, range=%TARGET_BPW_RANGE%, skip-bench=%SKIP_BENCH%^)
echo   BF16 GGUF        : %BF16_GGUF%
echo   Compress source  : %COMPRESS_SRC%
echo   Quant GGUF       : %QUANT_GGUF%
echo   Sections from    : %PACK_SECTIONS%
echo   Pack output      : %PACK_OUT% ^(name=%PACK_NAME%^)
echo   Base Python      : %BASE_PY_CMD%
echo   uv               : %UV_EXE%
echo   Dry run          : %DRY_RUN%
echo   Force rerun      : %FORCE_RERUN%
echo   Verbose          : %VERBOSE%
if "%VERBOSE%"=="1" echo   TRAIN_PY_CMD     : %TRAIN_PY_CMD%
if "%VERBOSE%"=="1" echo   CONVERT_PY_CMD   : %CONVERT_PY_CMD%
if "%VERBOSE%"=="1" echo   ABLITERATE_PY_CMD: %ABLITERATE_PY_CMD%
if "%VERBOSE%"=="1" echo   COMPRESS_PY_CMD  : %COMPRESS_PY_CMD%
echo ============================================================================

rem ---------------------------------------------------------------------------
rem Prerequisite checks
rem ---------------------------------------------------------------------------
set "PREREQ_FAIL=0"

if "%SKIP_TRAIN%"=="0" (
  if not exist "%TRAIN_FILE%" (
    call :report_issue "Missing train JSONL: %TRAIN_FILE%. Build preset data via tools\HosoBench\benchmarks\finetune_presets.py or pass --train-file."
  ) else (
    echo [OK] Train JSONL found: %TRAIN_FILE%
  )
  if not exist "%VAL_FILE%" (
    call :report_issue "Missing val JSONL: %VAL_FILE%. Build preset data via tools\HosoBench\benchmarks\finetune_presets.py or pass --val-file."
  ) else (
    echo [OK] Val JSONL found: %VAL_FILE%
  )
)

if "%NO_ABLITERATE%"=="0" (
  if not exist "%ABL_DIR%" (
    call :report_issue "Missing abliteration direction file: %ABL_DIR% (or pass --no-abliterate)."
  ) else (
    echo [OK] Abliteration direction found: %ABL_DIR%
  )
)

if "%SKIP_CONVERT_GGUF%"=="0" (
  if not exist "%CONVERT_SCRIPT%" (
    call :report_issue "Missing GGUF converter script: %CONVERT_SCRIPT%. Clone/build llama.cpp (see docs\compression\finetune.md) or pass --convert-script."
  ) else (
    echo [OK] GGUF converter script found: %CONVERT_SCRIPT%
  )
)

if "%SKIP_COMPRESS%"=="0" (
  if not exist "%LLAMA_DIR%\llama-quantize.exe" (
    call :report_issue "Missing llama-quantize.exe in %LLAMA_DIR%. Build llama.cpp (see docs\compression\finetune.md) or pass --llama-dir."
  ) else (
    echo [OK] llama-quantize.exe found: %LLAMA_DIR%\llama-quantize.exe
  )
)

if "%SKIP_IMATRIX%"=="0" if not exist "%IMATRIX%" (
  if not exist "%LLAMA_DIR%\llama-imatrix.exe" (
    call :report_issue "Missing llama-imatrix.exe in %LLAMA_DIR%. Build llama.cpp (see docs\compression\finetune.md), pass --llama-dir, or pass --skip-imatrix."
  ) else (
    echo [OK] llama-imatrix.exe found: %LLAMA_DIR%\llama-imatrix.exe
  )
)

if "%SKIP_PACK%"=="0" (
  if not defined PACK_SECTIONS (
    echo [WARN] No --sections-from pack found yet ^(checked models\Qwen4-35B-A3B-NVFP4.hosohoso and stage packs^). Stage 3 will build a sections source for Stage 7.
  ) else if not exist "%PACK_SECTIONS%" (
    echo [WARN] --sections-from pack does not exist: %PACK_SECTIONS%. Stage 7 will warn and skip pack conversion.
  ) else (
    echo [OK] Sections source pack found: %PACK_SECTIONS%
  )
)

if "%DRY_RUN%"=="0" if "%PREREQ_FAIL%"=="1" (
  echo [ERROR] Prerequisite check failed. Fix the items above or run with --dry-run to inspect commands.
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem Stage 1/7: Download HF base checkpoint
rem ---------------------------------------------------------------------------
echo.
echo [STAGE 1/7] Download HF base model ^(%REPO_ID% -^> %HF_DIR%^)
if "%SKIP_DOWNLOAD%"=="1" (
  echo   [SKIP] --skip-download set.
  goto :stage2
)
if not "%FORCE_DOWNLOAD%"=="0" goto :stage1_check_dry
call :hf_snapshot_complete
if errorlevel 1 goto :stage1_check_dry
echo   [SKIP] Snapshot already exists at %HF_DIR% ^(use --force-download to re-download^).
goto :stage1_pack_only
:stage1_pack_only
if "%PACK_STAGE1%"=="1" (
  if not exist "%STAGE1_PACK%" call :pack_stage_ckpt "1" "%STAGE1_PACK%" "%HF_DIR%" "%PACK_NAME%-stage1-base"
  if errorlevel 1 exit /b 1
) else (
  echo   [SKIP] Stage 1 .hosohoso pack disabled ^(pass --pack-stage1 to build a baseline pack^).
)
goto :stage2
:stage1_check_dry
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %HF_PY_CMD% -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], force_download=sys.argv[3]=='1')" "%REPO_ID%" "%HF_DIR%" "%FORCE_DOWNLOAD%"
  if "%PACK_STAGE1%"=="1" (
    call :pack_stage_ckpt "1" "%STAGE1_PACK%" "%HF_DIR%" "%PACK_NAME%-stage1-base"
  ) else (
    echo   [SKIP] Stage 1 .hosohoso pack disabled ^(pass --pack-stage1 to build a baseline pack^).
  )
  goto :stage2
)
if not defined HF_PY_CMD (
  echo [ERROR] No Python interpreter with huggingface_hub or uv available for download.
  exit /b 1
)
if not exist "%HF_DIR%" mkdir "%HF_DIR%"
if "%VERBOSE%"=="1" echo   [CMD] %HF_PY_CMD% -c "snapshot_download(repo_id=%REPO_ID%, local_dir=%HF_DIR%, force_download=%FORCE_DOWNLOAD%)"
%HF_PY_CMD% -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], force_download=sys.argv[3]=='1')" "%REPO_ID%" "%HF_DIR%" "%FORCE_DOWNLOAD%"
set "_RC=%errorlevel%"
if not "%_RC%"=="0" (
  echo [ERROR] Stage 1 failed: HF snapshot download exited with errorlevel %_RC%.
  exit /b %_RC%
)
if "%PACK_STAGE1%"=="1" (
  call :pack_stage_ckpt "1" "%STAGE1_PACK%" "%HF_DIR%" "%PACK_NAME%-stage1-base"
  if errorlevel 1 exit /b 1
) else (
  echo   [SKIP] Stage 1 .hosohoso pack disabled ^(pass --pack-stage1 to build a baseline pack^).
)

:stage2
rem ---------------------------------------------------------------------------
rem Stage 2/7: Optional Oathburn uncensoring
rem ---------------------------------------------------------------------------
echo.
echo [STAGE 2/7] Optional Oathburn uncensoring
if /i not "%UNCENSOR%"=="oathburn" (
  echo   [SKIP] Oathburn disabled ^(pass --uncensor oathburn to enable^).
  goto :stage3
)
set "OATHBURN_ARGS=--model "%HF_DIR%" --out-dir "%OATHBURN_DIR%" --trials %OATHBURN_TRIALS% --quantization %OATHBURN_QUANT%"
call :append_oathburn_args
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %BASE_PY_CMD% tools\HosoNuke\oathburn_stage.py %OATHBURN_ARGS%
  call :pack_stage_ckpt "2" "%STAGE2_PACK%" "%OATHBURN_DIR%" "%PACK_NAME%-stage2-oathburn"
  goto :stage3
)
if "%VERBOSE%"=="1" echo   [CMD] %BASE_PY_CMD% tools\HosoNuke\oathburn_stage.py %OATHBURN_ARGS%
%BASE_PY_CMD% tools\HosoNuke\oathburn_stage.py %OATHBURN_ARGS%
set "_RC=%errorlevel%"
if not "%_RC%"=="0" (
  echo [ERROR] Stage 2 failed: oathburn_stage.py exited with errorlevel %_RC%.
  exit /b %_RC%
)
call :pack_stage_ckpt "2" "%STAGE2_PACK%" "%OATHBURN_DIR%" "%PACK_NAME%-stage2-oathburn"
if errorlevel 1 exit /b 1
:stage3
rem ---------------------------------------------------------------------------
rem Stage 3/7: QLoRA fine-tune + merged BF16 export
rem ---------------------------------------------------------------------------
echo.
echo [STAGE 3/7] QLoRA fine-tune + merged BF16 export
if "%SKIP_TRAIN%"=="1" (
  echo   [SKIP] --skip-train set.
  goto :stage4
)
if not defined RESUME_CKPT if exist "%ADAPTER_DIR%\checkpoint-*" (
  set "RESUME_CKPT=auto"
  echo   [INFO] Found saved checkpoints under %ADAPTER_DIR%; using --resume-from-checkpoint auto.
)
set "TRAIN_EXTRA="
if defined OFFLOAD_EXPERTS set "TRAIN_EXTRA=%TRAIN_EXTRA% --offload-experts %OFFLOAD_EXPERTS%"
if defined RESUME_CKPT set "TRAIN_EXTRA=%TRAIN_EXTRA% --resume-from-checkpoint "%RESUME_CKPT%""
if "%NO_STALL%"=="1" set "TRAIN_EXTRA=%TRAIN_EXTRA% --no-stall"
if "%PACKING%"=="1" set "TRAIN_EXTRA=%TRAIN_EXTRA% --packing"
if defined OPTIM set "TRAIN_EXTRA=%TRAIN_EXTRA% --optim %OPTIM%"
if defined MAX_GRAD_NORM set "TRAIN_EXTRA=%TRAIN_EXTRA% --max-grad-norm %MAX_GRAD_NORM%"
if "%VERBOSE%"=="1" set "TRAIN_EXTRA=%TRAIN_EXTRA% --verbose"
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %TRAIN_PY_CMD% tools\HosoFinetune\train_knowledge.py --model "%TRAIN_MODEL%" --train "%TRAIN_FILE%" --val "%VAL_FILE%" --out "%ADAPTER_DIR%" --export-dir "%MERGED_DIR%" --max-steps %MAX_STEPS% --seq-len %SEQ_LEN% --lr %LR% --warmup-ratio %WARMUP_RATIO% --lr-scheduler-type %LR_SCHEDULER% --grad-accum %GRAD_ACCUM% --lora-r %LORA_R% --lora-alpha %LORA_ALPHA% --lora-dropout %LORA_DROPOUT% --early-stopping-patience %EARLY_STOPPING%%TRAIN_EXTRA%
  if "%PACK_INTERMEDIATES%"=="1" call :pack_stage_ckpt "3" "%STAGE3_PACK%" "%MERGED_DIR%" "%PACK_NAME%-stage3-merged"
  goto :stage4
)
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if "%VERBOSE%"=="1" echo   [CMD] %TRAIN_PY_CMD% tools\HosoFinetune\train_knowledge.py --model "%TRAIN_MODEL%" --train "%TRAIN_FILE%" --val "%VAL_FILE%" --out "%ADAPTER_DIR%" --export-dir "%MERGED_DIR%" --max-steps %MAX_STEPS% --seq-len %SEQ_LEN% --lr %LR% --warmup-ratio %WARMUP_RATIO% --lr-scheduler-type %LR_SCHEDULER% --grad-accum %GRAD_ACCUM% --lora-r %LORA_R% --lora-alpha %LORA_ALPHA% --lora-dropout %LORA_DROPOUT% --early-stopping-patience %EARLY_STOPPING%%TRAIN_EXTRA%
%TRAIN_PY_CMD% tools\HosoFinetune\train_knowledge.py --model "%TRAIN_MODEL%" --train "%TRAIN_FILE%" --val "%VAL_FILE%" --out "%ADAPTER_DIR%" --export-dir "%MERGED_DIR%" --max-steps %MAX_STEPS% --seq-len %SEQ_LEN% --lr %LR% --warmup-ratio %WARMUP_RATIO% --lr-scheduler-type %LR_SCHEDULER% --grad-accum %GRAD_ACCUM% --lora-r %LORA_R% --lora-alpha %LORA_ALPHA% --lora-dropout %LORA_DROPOUT% --early-stopping-patience %EARLY_STOPPING%%TRAIN_EXTRA%
set "_RC=%errorlevel%"
call :check_rc "Stage 3 failed: train_knowledge.py" || exit /b 1
if "%PACK_INTERMEDIATES%"=="1" (
  call :pack_stage_ckpt "3" "%STAGE3_PACK%" "%MERGED_DIR%" "%PACK_NAME%-stage3-merged"
  if errorlevel 1 exit /b 1
)
:stage4
if not defined PACK_SECTIONS if not "%SKIP_PACK%"=="1" if exist "%MERGED_DIR%\config.json" (
  echo   [INFO] No sections pack found; building the Stage 3 pack for Stage 7.
  call :pack_stage_ckpt "3" "%STAGE3_PACK%" "%MERGED_DIR%" "%PACK_NAME%-stage3-merged"
  if errorlevel 1 exit /b 1
  if "%DRY_RUN%"=="1" set "PACK_SECTIONS=%STAGE3_PACK%"
  if exist "%STAGE3_PACK%" set "PACK_SECTIONS=%STAGE3_PACK%"
)

rem ---------------------------------------------------------------------------
rem Stage 4/7: Optional MergeKit merge + convert BF16 HF checkpoint to GGUF
rem ---------------------------------------------------------------------------
echo.
echo [STAGE 4/7] Optional MergeKit merge + convert BF16 HF checkpoint to BF16 GGUF
if not defined MERGE_METHOD (
  echo   [SKIP] MergeKit disabled ^(pass --merge dare_ties to merge base + FT before GGUF export^).
  goto :stage4_convert
)
set "MERGEKIT_ARGS=--base "%TRAIN_MODEL%" --ft "%MERGED_DIR%" --out-dir "%MERGE_DIR%" --method %MERGE_METHOD% --weight %MERGE_WEIGHT% --density %MERGE_DENSITY% --dtype bfloat16"
if "%MERGE_FORCE%"=="1" set "MERGEKIT_ARGS=%MERGEKIT_ARGS% --force"
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %MERGEKIT_PY_CMD% tools\HosoFinetune\mergekit_stage.py %MERGEKIT_ARGS%
  goto :stage4_convert
)
if "%VERBOSE%"=="1" echo   [CMD] %MERGEKIT_PY_CMD% tools\HosoFinetune\mergekit_stage.py %MERGEKIT_ARGS%
%MERGEKIT_PY_CMD% tools\HosoFinetune\mergekit_stage.py %MERGEKIT_ARGS%
set "_RC=%errorlevel%"
call :check_rc "Stage 4 failed: mergekit_stage.py" || exit /b 1
:stage4_convert
if "%SKIP_CONVERT_GGUF%"=="1" (
  echo   [SKIP] --skip-convert-gguf set.
  goto :stage5
)
call :bf16_params_current
if not errorlevel 1 if not "%FORCE_RERUN%"=="1" (
  echo   [SKIP] BF16 GGUF matches its saved params: %BF16_GGUF%
  goto :stage4_packed
)
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %CONVERT_PY_CMD% "%CONVERT_SCRIPT%" "%EXPORT_HF_DIR%" --outfile "%BF16_GGUF%" --outtype bf16
) else (
  if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
  if "%VERBOSE%"=="1" echo   [CMD] %CONVERT_PY_CMD% "%CONVERT_SCRIPT%" "%EXPORT_HF_DIR%" --outfile "%BF16_GGUF%" --outtype bf16
  %CONVERT_PY_CMD% "%CONVERT_SCRIPT%" "%EXPORT_HF_DIR%" --outfile "%BF16_GGUF%" --outtype bf16
  if errorlevel 1 (
    echo [ERROR] Stage 4 failed: convert_hf_to_gguf.py.
    exit /b 1
  )
  call :write_bf16_params
)
:stage4_packed
call :pack_stage_gguf "4" "%STAGE4_PACK%" "%BF16_GGUF%" "%PACK_NAME%-stage4-bf16"
set "_RC=%errorlevel%"
call :check_rc "Stage 4 .hosohoso pack failed: convert.py" || exit /b 1

:stage5
rem ---------------------------------------------------------------------------
rem Stage 5/7: Abliteration + calibration text + imatrix
rem ---------------------------------------------------------------------------
echo.
echo [STAGE 5/7] Calibration text, direction abliteration, and imatrix

if "%NO_ABLITERATE%"=="1" (
  echo   [SKIP] Direction abliteration disabled ^(--no-abliterate^).
  goto :stage5_calib
)
call :abl_params_current
if not errorlevel 1 if not "%FORCE_RERUN%"=="1" (
  echo   [SKIP] Abliterated GGUF matches its saved params: %ABL_GGUF%
  goto :stage5_packed
)
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %ABLITERATE_PY_CMD% tools\HosoNuke\abliterate.py --model "%BF16_GGUF%" --out "%ABL_GGUF%" --direction "%ABL_DIR%" --layer %ABL_LAYER% --strength %ABL_STRENGTH% --force
) else (
  if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
  if "%VERBOSE%"=="1" echo   [CMD] %ABLITERATE_PY_CMD% tools\HosoNuke\abliterate.py --model "%BF16_GGUF%" --out "%ABL_GGUF%" --direction "%ABL_DIR%" --layer %ABL_LAYER% --strength %ABL_STRENGTH% --force
  %ABLITERATE_PY_CMD% tools\HosoNuke\abliterate.py --model "%BF16_GGUF%" --out "%ABL_GGUF%" --direction "%ABL_DIR%" --layer %ABL_LAYER% --strength %ABL_STRENGTH% --force
  if errorlevel 1 (
    echo [ERROR] Stage 5 failed: abliterate.py.
    exit /b 1
  )
  call :write_abl_params
)
:stage5_packed
call :pack_stage_gguf "5" "%STAGE5_PACK%" "%ABL_GGUF%" "%PACK_NAME%-stage5-abliterated"
set "_RC=%errorlevel%"
call :check_rc "Stage 5 .hosohoso pack failed: convert.py" || exit /b 1
:stage5_calib

set "CALIB_PARAMS=%CALIBRATION%.params.json"
call :calib_params_current
if not errorlevel 1 goto :calib_reuse
if exist "%CALIBRATION%" echo   [REGEN] Calibration params changed or sidecar missing; regenerating %CALIBRATION%.
goto :calib_generate
:calib_reuse
echo   [OK] Calibration file matches its saved params: %CALIBRATION%
goto :calib_done
:calib_generate
if "%DRY_RUN%"=="1" goto :calib_dry_run
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if "%VERBOSE%"=="1" echo   [CMD] generate calibration text "%CALIBRATION%" from "%TRAIN_FILE%" and "%VAL_FILE%"
%BASE_PY_CMD% -c "import json, pathlib, sys; out=pathlib.Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True); texts=[t.strip() for p in sys.argv[2:] for l in pathlib.Path(p).read_text(encoding='utf-8').splitlines() if l.strip() for t in [json.loads(l).get('text')] if isinstance(t, str) and t.strip()]; out.write_text('\n\n'.join(texts)+'\n', encoding='utf-8'); print(f'wrote {len(texts)} calibration entries to {out}')" "%CALIBRATION%" "%TRAIN_FILE%" "%VAL_FILE%"
set "_RC=%errorlevel%"
call :check_rc "Stage 5 failed: calibration text generation" || exit /b 1
call :write_calib_params
goto :calib_done
:calib_dry_run
echo   [DRY-RUN] generate calibration text "%CALIBRATION%" from "%TRAIN_FILE%" and "%VAL_FILE%"
:calib_done

set "IMATRIX_PARAMS=%IMATRIX%.params.json"
if "%SKIP_IMATRIX%"=="1" goto :imatrix_skip
call :imatrix_params_current
if not errorlevel 1 goto :imatrix_reuse
if exist "%IMATRIX%" if "%REUSE_IMATRIX%"=="1" goto :imatrix_keep
if exist "%IMATRIX%" echo   [INFO] Importance matrix params changed or sidecar missing; regenerating %IMATRIX%.
goto :imatrix_generate
:imatrix_skip
echo   [SKIP] Importance matrix generation disabled ^(--skip-imatrix^).
goto :imatrix_done
:imatrix_reuse
echo   [OK] Importance matrix matches its saved params: %IMATRIX%
goto :imatrix_done
:imatrix_keep
echo   [OK] Keeping existing importance matrix ^(--reuse-imatrix^): %IMATRIX%
goto :imatrix_done
:imatrix_generate
if /i "%QUANT_PRESET%"=="quality_4bit" (
  echo   [NOTE] quality_4bit BF16 model exceeds 64 GB RAM; llama-imatrix streams via mmap and --lazy-mode auto.
  echo          With ngl=%IMATRIX_NGL_EFF%, chunks=%IMATRIX_CHUNKS%, no-ppl=%IMATRIX_NO_PPL% expect several minutes per pass; pass --skip-imatrix if you prefer faster non-imatrix Q4_K quantization.
)
if "%DRY_RUN%"=="1" goto :imatrix_dry_run
if not "%IMATRIX_NGL_EFF%"=="0" goto :imatrix_exec_gpu
setlocal
set "CUDA_VISIBLE_DEVICES=-1"
if "%VERBOSE%"=="1" echo   [CMD] "%LLAMA_DIR%\llama-imatrix.exe" -m "%COMPRESS_SRC%" -f "%CALIBRATION%" -o "%IMATRIX%" %IMATRIX_ARGS%
"%LLAMA_DIR%\llama-imatrix.exe" -m "%COMPRESS_SRC%" -f "%CALIBRATION%" -o "%IMATRIX%" %IMATRIX_ARGS%
set "_IM_RC=%errorlevel%"
endlocal & set "_RC=%_IM_RC%"
goto :imatrix_rc
:imatrix_exec_gpu
if "%VERBOSE%"=="1" echo   [CMD] "%LLAMA_DIR%\llama-imatrix.exe" -m "%COMPRESS_SRC%" -f "%CALIBRATION%" -o "%IMATRIX%" %IMATRIX_ARGS%
"%LLAMA_DIR%\llama-imatrix.exe" -m "%COMPRESS_SRC%" -f "%CALIBRATION%" -o "%IMATRIX%" %IMATRIX_ARGS%
set "_RC=%errorlevel%"
:imatrix_rc
call :check_rc "Stage 5 failed: llama-imatrix.exe" || exit /b 1
call :write_imatrix_params
goto :imatrix_done
:imatrix_dry_run
echo   [DRY-RUN] "%LLAMA_DIR%\llama-imatrix.exe" -m "%COMPRESS_SRC%" -f "%CALIBRATION%" -o "%IMATRIX%" %IMATRIX_ARGS%
:imatrix_done

rem ---------------------------------------------------------------------------
rem Stage 6/7: Compress & quantize via auto_compress.py
rem ---------------------------------------------------------------------------
echo.
echo [STAGE 6/7] HosoHoso compression ^& quantization ^(%QUANT_PRESET%^)
if "%SKIP_COMPRESS%"=="1" (
  echo   [SKIP] --skip-compress set.
  goto :stage7
)
set "COMPRESS_ARGS=tools\HosoCompress\auto_compress.py --model "%COMPRESS_SRC%" --out "%QUANT_GGUF%" --llama-dir "%LLAMA_DIR%" --calibration "%CALIBRATION%" %QUANT_FLAGS%"
call :append_compress_args
call :compress_params_current
if not errorlevel 1 if not "%FORCE_RERUN%"=="1" (
  echo   [SKIP] Quantized GGUF matches its saved params: %QUANT_GGUF%
  goto :stage6_packed
)
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] %COMPRESS_PY_CMD% %COMPRESS_ARGS%
) else (
  if "%VERBOSE%"=="1" echo   [CMD] %COMPRESS_PY_CMD% %COMPRESS_ARGS%
  %COMPRESS_PY_CMD% %COMPRESS_ARGS%
  if errorlevel 1 (
    echo [ERROR] Stage 6 failed: auto_compress.py.
    exit /b 1
  )
  call :write_compress_params
)
:stage6_packed
call :pack_stage_gguf "6" "%STAGE6_PACK%" "%QUANT_GGUF%" "%PACK_NAME%-stage6-quantized"
if errorlevel 1 exit /b 1
:stage7

rem ---------------------------------------------------------------------------
rem Stage 7/7: Convert quantized GGUF to final .hosohoso pack
rem ---------------------------------------------------------------------------
echo.
echo [STAGE 7/7] Convert quantized GGUF to final .hosohoso pack
if "%SKIP_PACK%"=="1" (
  echo   [SKIP] --skip-pack set.
  goto :summary
)
for %%F in ("%PACK_OUT%") do set "PACK_PARENT=%%~dpF"
set "FINAL_SECTIONS=%PACK_SECTIONS%"
if not defined FINAL_SECTIONS if exist "%STAGE3_PACK%" set "FINAL_SECTIONS=%STAGE3_PACK%"
if not defined FINAL_SECTIONS if exist "%STAGE1_PACK%" set "FINAL_SECTIONS=%STAGE1_PACK%"
call :pack_params_current
if not errorlevel 1 if not "%FORCE_RERUN%"=="1" (
  echo   [SKIP] Final pack matches its saved params: %PACK_OUT%
  goto :summary
)
if "%DRY_RUN%"=="1" (
  if defined FINAL_SECTIONS (
    echo   [DRY-RUN] %BASE_PY_CMD% tools\HosoBuild\convert.py --gguf "%QUANT_GGUF%" --sections-from "%FINAL_SECTIONS%" --compat-bf16 --out "%PACK_OUT%" --name "%PACK_NAME%" --force
  ) else (
    echo   [DRY-RUN] %BASE_PY_CMD% tools\HosoBuild\convert.py --gguf "%QUANT_GGUF%" --sections-from "%STAGE3_PACK%" --compat-bf16 --out "%PACK_OUT%" --name "%PACK_NAME%" --force
  )
  goto :summary
)
if not exist "%PACK_PARENT%" mkdir "%PACK_PARENT%"
if defined FINAL_SECTIONS if exist "%FINAL_SECTIONS%" (
  if "%VERBOSE%"=="1" echo   [CMD] %BASE_PY_CMD% tools\HosoBuild\convert.py --gguf "%QUANT_GGUF%" --sections-from "%FINAL_SECTIONS%" --compat-bf16 --out "%PACK_OUT%" --name "%PACK_NAME%" --force
  %BASE_PY_CMD% tools\HosoBuild\convert.py --gguf "%QUANT_GGUF%" --sections-from "%FINAL_SECTIONS%" --compat-bf16 --out "%PACK_OUT%" --name "%PACK_NAME%" --force
  if errorlevel 1 (
    echo [ERROR] Stage 7 failed: convert.py.
    exit /b 1
  )
  call :write_pack_params
  goto :summary
)
if exist "%MERGED_DIR%\config.json" (
  echo   [INFO] No --sections-from pack available; packing final .hosohoso directly from "%MERGED_DIR%".
  set "_S7_EXDEV=--expert-device cpu"
  %BASE_PY_CMD% -c "import torch; assert torch.cuda.is_available()" >nul 2>nul
  if not errorlevel 1 set "_S7_EXDEV=--expert-device cuda --expert-batch 16"
  if "%VERBOSE%"=="1" echo   [CMD] %BASE_PY_CMD% tools\HosoBuild\convert.py --checkpoint "%MERGED_DIR%" --out "%PACK_OUT%" --name "%PACK_NAME%" %_S7_EXDEV% --force
  %BASE_PY_CMD% tools\HosoBuild\convert.py --checkpoint "%MERGED_DIR%" --out "%PACK_OUT%" --name "%PACK_NAME%" %_S7_EXDEV% --force
  if errorlevel 1 (
    echo [ERROR] Stage 7 failed: convert.py.
    exit /b 1
  )
  goto :summary
)
echo   [WARN] Skipping final .hosohoso conversion: no --sections-from pack or "%MERGED_DIR%\config.json" found.

:summary
echo.
echo ============================================================================
echo Pipeline summary
echo ============================================================================
echo   HF base checkpoint : %HF_DIR%
if "%PACK_STAGE1%"=="1" echo   Stage 1 hoso pack  : %STAGE1_PACK%
if /i "%UNCENSOR%"=="oathburn" echo   Oathburn checkpoint: %OATHBURN_DIR%
if /i "%UNCENSOR%"=="oathburn" echo   Stage 2 hoso pack  : %STAGE2_PACK%
echo   LoRA adapter       : %ADAPTER_DIR%
echo   Merged BF16 HF     : %MERGED_DIR%
if defined MERGE_METHOD echo   MergeKit HF output : %MERGE_DIR% ^(%MERGE_METHOD%, weight=%MERGE_WEIGHT%, density=%MERGE_DENSITY%^)
if "%PACK_INTERMEDIATES%"=="1" echo   Stage 3 hoso pack  : %STAGE3_PACK%
if "%PACK_INTERMEDIATES%"=="1" (
  echo   Stage 4 hoso pack  : %STAGE4_PACK%
)
echo   BF16 GGUF          : %BF16_GGUF%
if "%NO_ABLITERATE%"=="0" echo   Abliterated GGUF   : %ABL_GGUF%
if "%NO_ABLITERATE%"=="0" if "%PACK_INTERMEDIATES%"=="1" echo   Stage 5 hoso pack  : %STAGE5_PACK%
echo   Calibration text   : %CALIBRATION%
if "%SKIP_IMATRIX%"=="0" echo   Importance matrix  : %IMATRIX%
echo   Quantized GGUF     : %QUANT_GGUF%
if "%PACK_INTERMEDIATES%"=="1" echo   Stage 6 hoso pack  : %STAGE6_PACK%
echo   Final hoso pack    : %PACK_OUT%
echo ============================================================================
if "%DRY_RUN%"=="1" (
  echo Dry run complete. No files were downloaded, modified, or trained.
) else (
  echo Pipeline complete.
)
exit /b 0

rem ---------------------------------------------------------------------------
rem Subroutines
rem ---------------------------------------------------------------------------
:report_issue
if "%DRY_RUN%"=="1" goto :report_warn
echo [ERROR] %~1
set "PREREQ_FAIL=1"
exit /b 0
:check_rc
if "%_RC%"=="0" exit /b 0
echo [ERROR] %~1 exited with errorlevel %_RC%.
exit /b 1
:report_warn
echo [WARN] %~1
exit /b 0

:append_oathburn_args
if defined OATHBURN_TIME_LIMIT set "OATHBURN_ARGS=%OATHBURN_ARGS% --time-limit %OATHBURN_TIME_LIMIT%"
if "%OATHBURN_FORCE%"=="1" set "OATHBURN_ARGS=%OATHBURN_ARGS% --force"
exit /b 0

:append_compress_args
if "%SKIP_IMATRIX%"=="0" set "COMPRESS_ARGS=%COMPRESS_ARGS% --imatrix "%IMATRIX%""
if "%SKIP_BENCH%"=="1" set "COMPRESS_ARGS=%COMPRESS_ARGS% --skip-bench"
exit /b 0

:resolve_imatrix_args
rem Detect CUDA/Vulkan backend DLLs in LLAMA_DIR and assemble llama-imatrix flags.
set "IMATRIX_BACKEND=CPU (no GPU backend DLL in %LLAMA_DIR%)"
set "IMATRIX_HAS_GPU=0"
if exist "%LLAMA_DIR%\ggml-cuda.dll" (
  set "IMATRIX_BACKEND=CUDA (ggml-cuda.dll)"
  set "IMATRIX_HAS_GPU=1"
) else if exist "%LLAMA_DIR%\ggml-vulkan.dll" (
  set "IMATRIX_BACKEND=Vulkan (ggml-vulkan.dll)"
  set "IMATRIX_HAS_GPU=1"
)

set "IMATRIX_NGL_EFF=%IMATRIX_NGL%"
set "IMATRIX_AUTO_FIT=0"
if /i "%IMATRIX_NGL%"=="auto" (
  if "%IMATRIX_HAS_GPU%"=="1" (
    set "IMATRIX_NGL_EFF=auto"
    set "IMATRIX_AUTO_FIT=1"
  ) else (
    set "IMATRIX_NGL_EFF=0"
  )
) else (
  if "%IMATRIX_HAS_GPU%"=="0" if not "%IMATRIX_NGL%"=="0" (
    echo [WARN] No ggml-cuda.dll or ggml-vulkan.dll in %LLAMA_DIR%; falling back --imatrix-ngl from %IMATRIX_NGL% to 0 ^(CPU^).
    set "IMATRIX_NGL_EFF=0"
  )
)

rem Device and offload arguments.
rem In auto mode, pass -ngl auto -fit on -fitt 1024 -cmoe so llama.cpp keeps
rem routed 1.5 GiB/layer BF16 experts in host/mmap and puts attention/SSM/shared
rem (~0.085 GiB/layer = ~3.5 GiB total across 40 layers) on the GPU safely.
if "%IMATRIX_NGL_EFF%"=="0" (
  set "IMATRIX_ARGS=-dev none -ngl 0"
) else if "%IMATRIX_AUTO_FIT%"=="1" (
  set "IMATRIX_ARGS=-ngl auto -cmoe -fit on -fitt 1024"
) else (
  set "IMATRIX_ARGS=-ngl %IMATRIX_NGL_EFF%"
)

rem Context/batch/thread tuning for llama-imatrix.
rem Keep n_ctx=512 and -b 512 (n_seq=1) to avoid the 4x collect_imatrix size mismatch.
set "IMATRIX_ARGS=%IMATRIX_ARGS% -c 512 -b 512 -lzm auto"
if defined IMATRIX_CHUNKS if not "%IMATRIX_CHUNKS%"=="0" if not "%IMATRIX_CHUNKS%"=="-1" (
  set "IMATRIX_ARGS=%IMATRIX_ARGS% --chunks %IMATRIX_CHUNKS%"
)
if "%IMATRIX_NO_PPL%"=="1" (
  set "IMATRIX_ARGS=%IMATRIX_ARGS% --no-ppl"
)
exit /b 0

:pack_stage_ckpt
if "%SKIP_PACK%"=="1" exit /b 0
set "_PS_NUM=%~1"
set "_PS_OUT=%~2"
set "_PS_DIR=%~3"
set "_PS_NAME=%~4"
set "_PS_EXDEV=--expert-device cpu"
%BASE_PY_CMD% -c "import torch; assert torch.cuda.is_available()" >nul 2>nul
if not errorlevel 1 set "_PS_EXDEV=--expert-device cuda --expert-batch 16"
if "%DRY_RUN%"=="1" (
  echo   [DRY-RUN] [STAGE %_PS_NUM% HOSO] %BASE_PY_CMD% tools\HosoBuild\convert.py --checkpoint "%_PS_DIR%" --out "%_PS_OUT%" --name "%_PS_NAME%" %_PS_EXDEV% --force
  exit /b 0
)
if not exist "%STAGE_PACK_DIR%" mkdir "%STAGE_PACK_DIR%"
echo   [STAGE %_PS_NUM% HOSO] Packing "%_PS_DIR%" -^> "%_PS_OUT%" ^(%_PS_EXDEV%^)
if "%VERBOSE%"=="1" echo   [CMD] %BASE_PY_CMD% tools\HosoBuild\convert.py --checkpoint "%_PS_DIR%" --out "%_PS_OUT%" --name "%_PS_NAME%" %_PS_EXDEV% --force
%BASE_PY_CMD% tools\HosoBuild\convert.py --checkpoint "%_PS_DIR%" --out "%_PS_OUT%" --name "%_PS_NAME%" %_PS_EXDEV% --force
set "_RC=%errorlevel%"
if not "%_RC%"=="0" (
  echo [ERROR] Stage %_PS_NUM% .hosohoso pack failed: convert.py exited with errorlevel %_RC%.
  exit /b %_RC%
)
exit /b 0
:pack_stage_gguf
if "%SKIP_PACK%"=="1" exit /b 0
if not "%PACK_INTERMEDIATES%"=="1" (
  echo   [SKIP] Intermediate Stage %~1 .hosohoso pack disabled ^(pass --pack-intermediates to enable^).
  exit /b 0
)
set "_PG_NUM=%~1"
set "_PG_OUT=%~2"
set "_PG_GGUF=%~3"
set "_PG_NAME=%~4"
set "_PG_SEC=%PACK_SECTIONS%"
if not defined _PG_SEC if exist "%STAGE3_PACK%" set "_PG_SEC=%STAGE3_PACK%"
if not defined _PG_SEC if exist "%STAGE1_PACK%" set "_PG_SEC=%STAGE1_PACK%"
if "%DRY_RUN%"=="1" (
  if defined _PG_SEC (
    echo   [DRY-RUN] [STAGE %_PG_NUM% HOSO] %BASE_PY_CMD% tools\HosoBuild\convert.py --gguf "%_PG_GGUF%" --sections-from "%_PG_SEC%" --compat-bf16 --out "%_PG_OUT%" --name "%_PG_NAME%" --force
  ) else (
    echo   [DRY-RUN] [STAGE %_PG_NUM% HOSO] %BASE_PY_CMD% tools\HosoBuild\convert.py --gguf "%_PG_GGUF%" --sections-from "%STAGE3_PACK%" --compat-bf16 --out "%_PG_OUT%" --name "%_PG_NAME%" --force
  )
  exit /b 0
)
if not defined _PG_SEC (
  echo   [WARN] Stage %_PG_NUM% .hosohoso pack skipped: no sections-from pack available yet.
  exit /b 0
)
if not exist "%_PG_SEC%" (
  echo   [WARN] Stage %_PG_NUM% .hosohoso pack skipped: sections-from pack not found: %_PG_SEC%.
  exit /b 0
)
if not exist "%STAGE_PACK_DIR%" mkdir "%STAGE_PACK_DIR%"
echo   [STAGE %_PG_NUM% HOSO] Packing "%_PG_GGUF%" -^> "%_PG_OUT%" ^(sections-from "%_PG_SEC%"^)
if "%VERBOSE%"=="1" echo   [CMD] %BASE_PY_CMD% tools\HosoBuild\convert.py --gguf "%_PG_GGUF%" --sections-from "%_PG_SEC%" --compat-bf16 --out "%_PG_OUT%" --name "%_PG_NAME%" --force
%BASE_PY_CMD% tools\HosoBuild\convert.py --gguf "%_PG_GGUF%" --sections-from "%_PG_SEC%" --compat-bf16 --out "%_PG_OUT%" --name "%_PG_NAME%" --force
set "_RC=%errorlevel%"
if not "%_RC%"=="0" (
  echo [ERROR] Stage %_PG_NUM% .hosohoso pack failed: convert.py exited with errorlevel %_RC%.
  exit /b %_RC%
)
exit /b 0
:hf_snapshot_complete
if not defined BASE_PY_CMD exit /b 1
if not exist "%HF_DIR%\config.json" exit /b 1
if not exist "%HF_DIR%\model.safetensors.index.json" exit /b 1
%BASE_PY_CMD% -c "import json, os, sys; d=sys.argv[1]; idx=json.load(open(os.path.join(d, 'model.safetensors.index.json'), encoding='utf-8')); shards=sorted(set(idx.get('weight_map', {}).values())); missing=[s for s in shards if not os.path.isfile(os.path.join(d, s))]; tok=any(os.path.exists(os.path.join(d, f)) for f in ('tokenizer.json', 'tokenizer.model', 'vocab.json', 'tiktoken.model', 'tokenizer-compat')) and os.path.isfile(os.path.join(d, 'tokenizer_config.json')); sys.exit(0 if shards and not missing and tok else 1)" "%HF_DIR%" >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:bf16_params_current
if not defined BASE_PY_CMD exit /b 1
%BASE_PY_CMD% -c "import json, os, sys; p, src, conv, outtype = sys.argv[1:5]; files = [os.path.join(src, f) for f in os.listdir(src) if f.endswith(('.safetensors', '.json'))] if os.path.isdir(src) else []; want = {'source': os.path.abspath(src), 'mtime': max([os.path.getmtime(f) for f in files], default=0), 'bytes': sum(os.path.getsize(f) for f in files), 'convert': os.path.abspath(conv), 'outtype': outtype}; cur = json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else None; sys.exit(0 if cur == want else 1)" "%BF16_GGUF%.params.json" "%EXPORT_HF_DIR%" "%CONVERT_SCRIPT%" bf16 >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:write_bf16_params
if not defined BASE_PY_CMD exit /b 0
%BASE_PY_CMD% -c "import json, os, sys; p, src, conv, outtype = sys.argv[1:5]; files = [os.path.join(src, f) for f in os.listdir(src) if f.endswith(('.safetensors', '.json'))] if os.path.isdir(src) else []; want = {'source': os.path.abspath(src), 'mtime': max([os.path.getmtime(f) for f in files], default=0), 'bytes': sum(os.path.getsize(f) for f in files), 'convert': os.path.abspath(conv), 'outtype': outtype}; open(p, 'w', encoding='utf-8').write(json.dumps(want, sort_keys=True))" "%BF16_GGUF%.params.json" "%EXPORT_HF_DIR%" "%CONVERT_SCRIPT%" bf16
exit /b 0

:abl_params_current
if not defined BASE_PY_CMD exit /b 1
%BASE_PY_CMD% -c "import json, os, sys; p, model, direction, layer, strength = sys.argv[1:6]; want = {'model': os.path.abspath(model), 'model_mtime': os.path.getmtime(model), 'direction': os.path.abspath(direction), 'direction_mtime': os.path.getmtime(direction), 'layer': int(layer), 'strength': float(strength)}; cur = json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else None; sys.exit(0 if cur == want else 1)" "%ABL_GGUF%.params.json" "%BF16_GGUF%" "%ABL_DIR%" "%ABL_LAYER%" "%ABL_STRENGTH%" >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:write_abl_params
if not defined BASE_PY_CMD exit /b 0
%BASE_PY_CMD% -c "import json, os, sys; p, model, direction, layer, strength = sys.argv[1:6]; want = {'model': os.path.abspath(model), 'model_mtime': os.path.getmtime(model), 'direction': os.path.abspath(direction), 'direction_mtime': os.path.getmtime(direction), 'layer': int(layer), 'strength': float(strength)}; open(p, 'w', encoding='utf-8').write(json.dumps(want, sort_keys=True))" "%ABL_GGUF%.params.json" "%BF16_GGUF%" "%ABL_DIR%" "%ABL_LAYER%" "%ABL_STRENGTH%"
exit /b 0

:compress_params_current
if not defined BASE_PY_CMD exit /b 1
%BASE_PY_CMD% -c "import json, os, sys; p, model, calib, imatrix, flags, llama, skip_im, skip_bench = sys.argv[1:9]; m = lambda x: os.path.getmtime(x) if x and os.path.isfile(x) else 0; want = {'model': os.path.abspath(model), 'model_mtime': m(model), 'calibration': os.path.abspath(calib), 'calibration_mtime': m(calib), 'imatrix': os.path.abspath(imatrix) if skip_im != '1' else '', 'imatrix_mtime': m(imatrix) if skip_im != '1' else 0, 'flags': flags, 'llama': os.path.abspath(llama), 'skip_bench': skip_bench}; cur = json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else None; sys.exit(0 if cur == want else 1)" "%QUANT_GGUF%.params.json" "%COMPRESS_SRC%" "%CALIBRATION%" "%IMATRIX%" "%QUANT_FLAGS%" "%LLAMA_DIR%" "%SKIP_IMATRIX%" "%SKIP_BENCH%" >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:write_compress_params
if not defined BASE_PY_CMD exit /b 0
%BASE_PY_CMD% -c "import json, os, sys; p, model, calib, imatrix, flags, llama, skip_im, skip_bench = sys.argv[1:9]; m = lambda x: os.path.getmtime(x) if x and os.path.isfile(x) else 0; want = {'model': os.path.abspath(model), 'model_mtime': m(model), 'calibration': os.path.abspath(calib), 'calibration_mtime': m(calib), 'imatrix': os.path.abspath(imatrix) if skip_im != '1' else '', 'imatrix_mtime': m(imatrix) if skip_im != '1' else 0, 'flags': flags, 'llama': os.path.abspath(llama), 'skip_bench': skip_bench}; open(p, 'w', encoding='utf-8').write(json.dumps(want, sort_keys=True))" "%QUANT_GGUF%.params.json" "%COMPRESS_SRC%" "%CALIBRATION%" "%IMATRIX%" "%QUANT_FLAGS%" "%LLAMA_DIR%" "%SKIP_IMATRIX%" "%SKIP_BENCH%"
exit /b 0

:pack_params_current
if not defined BASE_PY_CMD exit /b 1
%BASE_PY_CMD% -c "import json, os, sys; p, gguf, sections, name, compat = sys.argv[1:6]; want = {'gguf': os.path.abspath(gguf), 'gguf_mtime': os.path.getmtime(gguf), 'sections': os.path.abspath(sections), 'sections_mtime': os.path.getmtime(sections), 'name': name, 'compat': compat}; cur = json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else None; sys.exit(0 if cur == want else 1)" "%PACK_OUT%.params.json" "%QUANT_GGUF%" "%FINAL_SECTIONS%" "%PACK_NAME%" 1 >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:write_pack_params
if not defined BASE_PY_CMD exit /b 0
%BASE_PY_CMD% -c "import json, os, sys; p, gguf, sections, name, compat = sys.argv[1:6]; want = {'gguf': os.path.abspath(gguf), 'gguf_mtime': os.path.getmtime(gguf), 'sections': os.path.abspath(sections), 'sections_mtime': os.path.getmtime(sections), 'name': name, 'compat': compat}; open(p, 'w', encoding='utf-8').write(json.dumps(want, sort_keys=True))" "%PACK_OUT%.params.json" "%QUANT_GGUF%" "%FINAL_SECTIONS%" "%PACK_NAME%" 1
exit /b 0

:calib_params_current
if not defined BASE_PY_CMD exit /b 1
%BASE_PY_CMD% -c "import json, os, sys; p=sys.argv[1]; want={'train': sys.argv[2], 'val': sys.argv[3]}; cur=json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else None; sys.exit(0 if cur==want else 1)" "%CALIB_PARAMS%" "%TRAIN_FILE%" "%VAL_FILE%" >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:write_calib_params
if not defined BASE_PY_CMD exit /b 0
%BASE_PY_CMD% -c "import json, sys; open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps({'train': sys.argv[2], 'val': sys.argv[3]}, sort_keys=True))" "%CALIB_PARAMS%" "%TRAIN_FILE%" "%VAL_FILE%"
exit /b 0

:imatrix_params_current
if not defined BASE_PY_CMD exit /b 1
%BASE_PY_CMD% -c "import json, os, sys; p=sys.argv[1]; want={'model': sys.argv[2], 'calibration': sys.argv[3], 'args': sys.argv[4]}; cur=json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else None; sys.exit(0 if cur==want else 1)" "%IMATRIX_PARAMS%" "%COMPRESS_SRC%" "%CALIBRATION%" "%IMATRIX_ARGS%" >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:write_imatrix_params
if not defined BASE_PY_CMD exit /b 0
%BASE_PY_CMD% -c "import json, sys; open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps({'model': sys.argv[2], 'calibration': sys.argv[3], 'args': sys.argv[4]}, sort_keys=True))" "%IMATRIX_PARAMS%" "%COMPRESS_SRC%" "%CALIBRATION%" "%IMATRIX_ARGS%"
exit /b 0

:find_base_python
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; assert sys.version_info >= (3, 12)" >nul 2>nul
  if not errorlevel 1 (
    set "BASE_PY_CMD=".venv\Scripts\python.exe""
    exit /b 0
  )
)
where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    set "BASE_PY_CMD=py -3.12"
    exit /b 0
  )
  py -3 -c "import sys; assert sys.version_info >= (3, 12)" >nul 2>nul
  if not errorlevel 1 (
    set "BASE_PY_CMD=py -3"
    exit /b 0
  )
)
where python >nul 2>nul
if not errorlevel 1 (
  python -c "import sys; assert sys.version_info >= (3, 12)" >nul 2>nul
  if not errorlevel 1 (
    set "BASE_PY_CMD=python"
    exit /b 0
  )
)
if defined UV_EXE (
  set "BASE_PY_CMD="%UV_EXE%" run python"
  exit /b 0
)
echo [ERROR] Python 3.12+ not found - install Python 3.12+, uv, or run setup_hoso.cmd.
exit /b 1

:select_hf_py
set "HF_PY_CMD="
if defined BASE_PY_CMD (
  %BASE_PY_CMD% -c "import huggingface_hub" >nul 2>nul
  if not errorlevel 1 (
    set "HF_PY_CMD=%BASE_PY_CMD%"
    exit /b 0
  )
)
if defined UV_EXE (
  set "HF_PY_CMD="%UV_EXE%" run --with huggingface_hub python"
  echo [INFO] huggingface_hub not in base Python; using uv fallback for Stage 1.
  exit /b 0
)
echo [WARN] huggingface_hub not found in base Python and uv is not on PATH.
exit /b 0

:select_train_py
if defined PY_TRAIN (
  if exist "%PY_TRAIN%" (
    set "TRAIN_PY_CMD="%PY_TRAIN%""
  ) else (
    set "TRAIN_PY_CMD=%PY_TRAIN%"
  )
  echo [INFO] Using PY_TRAIN override for Stage 3: %TRAIN_PY_CMD%
  exit /b 0
)
if defined BASE_PY_CMD (
  %BASE_PY_CMD% -c "import torch, transformers, peft, bitsandbytes, accelerate, safetensors, numpy, tiktoken; assert torch.cuda.is_available()" >nul 2>nul
  if not errorlevel 1 (
    set "TRAIN_PY_CMD=%BASE_PY_CMD%"
    exit /b 0
  )
)
if defined UV_EXE (
  set "TRAIN_PY_CMD="%UV_EXE%" run --with torch==2.11.0+cu128 --with transformers --with peft --with bitsandbytes --with accelerate --with safetensors --with numpy --with tiktoken --extra-index-url https://download.pytorch.org/whl/cu128 python"
  echo [WARN] Base Python lacks CUDA torch or training deps ^(peft/bitsandbytes/accelerate^); Stage 3 will use uv run with torch==2.11.0+cu128.
) else (
  set "TRAIN_PY_CMD="
  echo [ERROR] No Python with CUDA torch/training deps and no uv on PATH for Stage 3. Install Python 3.12+ deps, install uv, or set PY_TRAIN.
  exit /b 1
)
exit /b 0

:select_convert_py
if defined PY_TRAIN (
  if exist "%PY_TRAIN%" (
    set "CONVERT_PY_CMD="%PY_TRAIN%""
  ) else (
    set "CONVERT_PY_CMD=%PY_TRAIN%"
  )
  exit /b 0
)
if defined BASE_PY_CMD (
  %BASE_PY_CMD% -c "import torch, transformers, numpy, tiktoken" >nul 2>nul
  if not errorlevel 1 (
    set "CONVERT_PY_CMD=%BASE_PY_CMD%"
    exit /b 0
  )
)
if defined UV_EXE (
  set "CONVERT_PY_CMD="%UV_EXE%" run --with torch --with transformers --with numpy --with tiktoken python"
  echo [INFO] Base Python lacks torch/transformers/numpy; Stage 4 will use uv fallback.
) else (
  set "CONVERT_PY_CMD="
  echo [ERROR] No Python with torch/transformers/numpy/tiktoken and no uv on PATH for Stage 4. Install Python 3.12+ deps or uv.
  exit /b 1
)
exit /b 0

:select_abliterate_py
if defined BASE_PY_CMD (
  %BASE_PY_CMD% -c "import numpy, gguf" >nul 2>nul
  if not errorlevel 1 (
    set "ABLITERATE_PY_CMD=%BASE_PY_CMD%"
    exit /b 0
  )
)
if defined UV_EXE (
  set "ABLITERATE_PY_CMD="%UV_EXE%" run --with numpy --with gguf python"
  echo [INFO] Base Python lacks numpy or gguf; Stage 5 abliterate.py will use uv fallback.
) else (
  set "ABLITERATE_PY_CMD="
  echo [ERROR] No Python with numpy/gguf and no uv on PATH for Stage 5 abliterate.py. Install Python 3.12+ deps or uv.
  exit /b 1
)
exit /b 0

:select_compress_py
if defined BASE_PY_CMD (
  %BASE_PY_CMD% -c "import numpy" >nul 2>nul
  if not errorlevel 1 (
    set "COMPRESS_PY_CMD=%BASE_PY_CMD%"
    exit /b 0
  )
)
if defined UV_EXE (
  set "COMPRESS_PY_CMD="%UV_EXE%" run --with numpy python"
  echo [INFO] Base Python lacks numpy; Stage 6 auto_compress.py will use uv fallback.
) else (
  set "COMPRESS_PY_CMD="
  echo [ERROR] No Python with numpy and no uv on PATH for Stage 6 auto_compress.py. Install Python 3.12+ deps or uv.
  exit /b 1
)
exit /b 0

:select_mergekit_py
if defined BASE_PY_CMD (
  %BASE_PY_CMD% -c "import numpy" >nul 2>nul
  if not errorlevel 1 (
    set "MERGEKIT_PY_CMD=%BASE_PY_CMD%"
    exit /b 0
  )
)
if defined UV_EXE (
  set "MERGEKIT_PY_CMD="%UV_EXE%" run --with numpy python"
  echo [INFO] numpy not in base Python; Stage 4 mergekit_stage.py will use uv fallback.
  exit /b 0
)
set "MERGEKIT_PY_CMD="
echo [ERROR] No Python with numpy and no uv on PATH for Stage 4 mergekit_stage.py.
exit /b 1

:show_help
echo Usage: %~nx0 [options]
echo.
echo Runs the full Qwen4-35B-A3B pipeline:
echo   1/7 Download HF checkpoint via huggingface_hub.snapshot_download
echo   2/7 Optional Oathburn uncensoring (--uncensor oathburn)
echo   3/7 QLoRA fine-tune + merged BF16 HF export (train_knowledge.py)
echo   4/7 Convert merged BF16 HF checkpoint to BF16 GGUF
echo   5/7 Direction abliteration + calibration.txt + imatrix (CPU or GPU offload)
echo   6/7 Compress and quantize GGUF (auto_compress.py)
echo   7/7 Convert quantized GGUF to .hosohoso pack (tools\HosoBuild\convert.py)
echo.
echo Options:
echo   --repo REPO               HF repo ID or URL (default: Qwen/Qwen4-35B-A3B)
echo   --out-dir DIR             Output root directory (default: out\qwen4-35b-a3b-full)
echo   --hf-dir DIR              HF base snapshot dir (default: ^<out-dir^>\hf-base)
echo   --force-download          Re-download even if snapshot exists
echo   --force-rerun             Rerun Stage 4-7 outputs even when their saved params match
echo   --preset NAME             Benchmark preset under data\benchmarks\finetune\ (default: general)
echo   --train-file PATH         Override preset train.jsonl
echo   --val-file PATH           Override preset val.jsonl
echo   --max-steps N             QLoRA max-step ceiling; stops early on overfit (default: 40)
echo   --seq-len N               QLoRA sequence length (default: 1024)
echo   --lr RATE                 Learning rate (default: 2e-4)
echo   --warmup-ratio F          LR warmup ratio (default: 0.05)
echo   --early-stopping-patience N Stop after N evals without validation improvement and save the best checkpoint (default: 2)
echo   --no-stall                Stop on stalled or divergent loss and save the best checkpoint (default: on)
echo   --packing                 Pack short training records into seq-len chunks (default: on)
echo   --no-packing              Disable sample packing
echo   --optim NAME              auto^|paged_adamw_8bit^|adamw_8bit^|adamw_torch_fused (default: auto)
echo   --max-grad-norm F         Gradient clipping norm (default: 0.5)
echo   --lr-scheduler-type T     LR scheduler type (default: cosine)
echo   --grad-accum N            Gradient accumulation steps (default: 8)
echo   --lora-r N                LoRA rank (default: 16)
echo   --lora-alpha N            LoRA alpha (default: 32)
echo   --lora-dropout F          LoRA dropout (default: 0.1)
echo   --offload-experts N       CPU-offloaded expert layers (default: auto for qwen4_moe, or pass int)
echo   --resume-from-checkpoint P Resume QLoRA training from checkpoint dir (or "auto")
echo   --pack-stage1             Pack Stage 1 HF base checkpoint to .hosohoso (skipped by default)
echo   --pack-intermediates      Pack intermediate Stage 4/5/6 .hosohoso files (skipped by default)
echo   --uncensor oathburn       Enable Stage 2 Oathburn uncensoring before fine-tuning
echo   --oathburn-trials N       Oathburn trials (default: 20)
echo   --oathburn-time-limit S   Oathburn time limit in seconds (optional)
echo   --oathburn-quantization Q none^|bnb_4bit (default: bnb_4bit)
echo   --oathburn-dir DIR        Oathburn output dir (default: ^<out-dir^>\hf-oathburn)
echo   --oathburn-force          Rerun Oathburn even if output exists
echo   --abliterate-direction P  Refusal direction .npy/.npz (default: data\abliteration\qwen4_refusal_dirs.npy)
echo   --abliterate-layer N      Abliteration layer (default: 16)
echo   --abliterate-strength F   Abliteration strength (default: 1.5)
echo   --no-abliterate           Disable direction-based abliteration
echo   --merge METHOD            Merge base + FT via MergeKit before GGUF export (dare_ties^|dare_linear^|ties^|della^|della_linear^|slerp^|linear^|task_arithmetic)
echo   --merge-weight F          FT blend weight in [0, 1] (default: 0.5)
echo   --merge-density F         Task-vector density for DARE/TIES/DELLA (default: 0.5)
echo   --merge-dir DIR           Merged HF checkpoint dir (default: ^<out-dir^>\hf-merged)
echo   --merge-force             Rerun MergeKit even if matching output exists
echo   --llama-dir DIR           llama.cpp bin dir (auto-detects llama.cpp\build\bin, temp\localai-rerun\llama.cpp-build-src\build\bin, bin\llama)
echo   --convert-script PATH     convert_hf_to_gguf.py path (auto-detects llama.cpp and temp\localai-rerun\llama.cpp-*)
echo   --calibration PATH        Calibration text file (default: ^<out-dir^>\calibration.txt)
echo   --imatrix PATH            Importance matrix path (default: ^<out-dir^>\qwen4-imatrix.gguf)
echo   --imatrix-ngl N           GPU layers for llama-imatrix: int^|auto (default: 0; auto tries GPU offload)
echo   --imatrix-chunks N        Max calibration chunks for llama-imatrix (default: 40; 0 or -1 = all)
echo   --imatrix-no-ppl          Skip perplexity tracking in llama-imatrix (default: on)
echo   --imatrix-ppl             Enable perplexity tracking in llama-imatrix
echo   --skip-imatrix            Skip importance matrix generation
echo   --reuse-imatrix           Reuse an existing importance matrix when its params sidecar is missing or differs
echo   --quant-preset P          balanced^|quality_4bit^|speed^|asymmetric^|auto (default: balanced)
echo   --target-bpw F            Target bpw for balanced/speed/asymmetric/auto (default: 4.0)
echo   --target-bpw-range R      Total bpw guardrail for balanced (default: 3.5,4.5)
echo   --skip-bench              Pass --skip-bench to auto_compress.py
echo   --sections-from PATH      Base .hosohoso pack for tokenizer/drafter/vision sections
echo   --pack-out PATH           Output .hosohoso pack (default: models\Qwen4-35B-A3B-FT-Abliterated-4bit.hosohoso)
echo   --pack-name NAME          Output pack name (default: Qwen4-35B-A3B-FT-Abliterated-4bit)
echo   --skip-download           Skip Stage 1
echo   --skip-train              Skip Stage 3
echo   --skip-convert-gguf       Skip Stage 4
echo   --skip-compress           Skip Stage 6
echo   --skip-pack               Skip Stage 7
echo   --dry-run                 Print resolved paths, prerequisite checks, and commands without running
echo   --verbose                 Log resolved commands, interpreters, and training details (default: on)
echo   --no-verbose              Disable verbose command logging
echo   -h, --help                Show this help and exit
echo.
echo Calibration and imatrix outputs keep a .params.json sidecar; a missing or
echo changed sidecar regenerates the file once ^(--reuse-imatrix keeps the imatrix^).
echo.
echo Environment overrides:
echo   Every option above has a matching env var (e.g. REPO, OUT_DIR, PRESET,
echo   QUANT_PRESET, TARGET_BPW, TARGET_BPW_RANGE, LLAMA_DIR, SECTIONS_FROM, PY_TRAIN).
exit /b 0
