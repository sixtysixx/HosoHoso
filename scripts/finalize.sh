#!/usr/bin/env bash
# Post-process the evaluation chain: fold the 4K/32K phase tags into one tag per
# model, then build the summary table and the verdict.
set -eu
ROOT="C:/Users/sixxx/Documents/development/BasaltAda_local_ai"
PY="C:/Users/sixxx/Documents/development/inkling2mini-lora/.venv/Scripts/python.exe"
cd "$ROOT"

fold() {
  local tag="$1"
  for b in ifeval ifbench mmlu_pro arc_agi_2; do
    [ -f "results/${tag}_256k_${b}.json" ] && mv -f "results/${tag}_256k_${b}.json" "results/${tag}_${b}.json"
  done
}

fold baseline
fold iq4xs
fold iq4xs_screen 2>/dev/null || true

"$PY" scripts/summarize.py --baseline baseline --candidate iq4xs
