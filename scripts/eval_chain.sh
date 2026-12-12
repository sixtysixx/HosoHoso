#!/usr/bin/env bash
# Full evaluation chain at 262,144-token context (the 256K target).
# nvfp4 KV keeps the 256K pool at ~7 GiB, so the same flags serve every benchmark.
#
#   bash scripts/eval_chain.sh
#
# Each phase starts basalt.exe serve itself, verifies the served alias, runs the
# benchmarks, and kills the server. Phase logs: logs/chain_<phase>.log; progress
# is also echoed to stdout so a supervisor can follow it.
set -u

ROOT="C:/Users/sixxx/Documents/development/BasaltAda_local_ai"
BASALT="$ROOT"
PY="C:/Users/sixxx/Documents/development/inkling2mini-lora/.venv/Scripts/python.exe"
HEALTH="http://127.0.0.1:8099/health"
MODELS="http://127.0.0.1:8099/v1/models"

stop_servers() {
  MSYS2_ARG_CONV_EXCL='*' taskkill /F /IM basalt.exe >/dev/null 2>&1
  for pid in $(netstat -ano 2>/dev/null | grep ':8099 ' | grep LISTENING | awk '{print $5}' | sort -u); do
    MSYS2_ARG_CONV_EXCL='*' taskkill /F /PID "$pid" >/dev/null 2>&1
  done
  for _ in $(seq 1 20); do
    tasklist 2>/dev/null | grep -qi basalt.exe || return 0
    sleep 1
  done
  echo "[chain] basalt.exe still running after kill" >&2
  return 1
}

run_phase() {
  local name="$1" config="$2" model="$3"; shift 3
  local benches=("$@")
  local log="$ROOT/logs/chain_${name}.log"

  echo "[chain] phase $name model=$model benches=${benches[*]}" | tee "$log"
  stop_servers

  ( cd "$BASALT" && ./bin/basalt.exe serve --config "$config" --expert-cache 900 --spec 0 \
      --vram-reserve-mib 512 >> "$log" 2>&1 ) &

  local deadline=$((SECONDS + 900))
  until curl -s --max-time 5 "$HEALTH" | grep -q '"loaded": true'; do
    if [ $SECONDS -gt $deadline ]; then echo "[chain] $name: server never loaded" | tee -a "$log"; return 1; fi
    sleep 3
  done
  if ! curl -s --max-time 10 "$MODELS" | grep -q "$model"; then
    echo "[chain] $name: served model is not $model; aborting phase" | tee -a "$log"
    stop_servers
    return 1
  fi
  echo "[chain] $name: server ready (alias verified)" | tee -a "$log"

  "$PY" "$ROOT/scripts/run_benchmarks.py" --tag "$name" --model "$model" --bench "${benches[@]}" 2>&1 | tee -a "$log"
  local rc=${PIPESTATUS[0]}
  echo "[chain] $name: benches rc=$rc" | tee -a "$log"
  stop_servers
  return $rc
}

# baseline IFEval at 256K already completed: results/baseline_256k_ifeval.json (440/541)
run_phase baseline_256k "$ROOT/configs/serve_baseline_256k.json" "inkling-abliterated-baseline-256k" ifbench mmlu_pro arc_agi_2
run_phase iq4xs_256k   "$ROOT/configs/serve_iq4xs_256k.json"   "inkling-iq4xs-256k"                ifeval ifbench mmlu_pro arc_agi_2

echo "[chain] done"
