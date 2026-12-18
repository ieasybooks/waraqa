#!/usr/bin/env bash
# Gate 3 CPU latency re-time on main-pc, run AFTER gate3_gpu_queue.sh finishes, on an idle host.
# Same 100 frozen IDs as the GPU latency track (kitab_hindawi:0..49 + misraj_dococr:0..49).
# Waraqa uses --limit 50; the Tesseract runner has no --limit, so it runs the two full sets
# (~600 items, a few minutes) and only the first 50 IDs per set are used for latency.
set -u
BASE="${WARAQA_EVAL_ROOT:?set WARAQA_EVAL_ROOT to the evaluation working directory}"
T="$BASE/tools"
cd "$BASE" || exit 1
export HF_HOME="$BASE/hf_cache" HF_HUB_OFFLINE=1
LOG="$BASE/runs/gate3_cpu_latency.log"
LOADLOG="$BASE/runs/gate3_host_load.tsv"
STATE="$BASE/runs/gate3_cpu_latency.state"
LAT="$BASE/runs/latency_v1"
WPY="$BASE/waraqa/.venv/bin/python"
mkdir -p "$LAT"

say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
state() { echo "$*" > "$STATE"; say "STATE $*"; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
foreign() { pgrep -f 'remotion render|chrome-headless-shell' >/dev/null; }
quiet_now() {
  local used load
  used=$(gpu_used); load=$(cut -d' ' -f1 /proc/loadavg)
  ! foreign && [ "${used:-99999}" -lt 1500 ] && awk -v l="$load" 'BEGIN{exit !(l < 6)}'
}
wait_quiet() {
  local ok=0
  state "waiting_for_quiet $1"
  while [ "$ok" -lt 20 ]; do
    if quiet_now; then ok=$((ok + 1)); else ok=0; fi
    sleep 30
  done
  say "quiet for 10 min before $1"
}
ensure_quiet() { if ! quiet_now; then wait_quiet "$1"; fi; }
start_sidecar() {
  local out="$1"
  (
    while true; do
      rows=$(cat "$out"/*.jsonl 2>/dev/null | wc -l)
      g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
      fr=0; foreign && fr=1
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$(basename "$out")" \
        "$(cut -d' ' -f1 /proc/loadavg)" "${g%%,*}" "${g##*,}" "$rows" "$fr" >> "$LOADLOG"
      sleep 15
    done
  ) &
  SIDECAR=$!
}
job() {
  local name="$1" out="$2"; shift 2
  ensure_quiet "$name"
  state "running $name"
  start_sidecar "$out"
  "$@" >> "$LOG" 2>&1 < /dev/null
  local rc=$?
  kill "$SIDECAR" 2>/dev/null; wait "$SIDECAR" 2>/dev/null
  say "$name exited rc=$rc"
}

state "waiting_for_gpu_queue"
until [ "$(cat "$BASE/runs/gate3_queue.state" 2>/dev/null)" = "all_done" ]; do sleep 60; done
wait_quiet start

job lat_waraqa_v1_fp16 "$LAT/waraqa_v1_fp16" bash -c "cd '$BASE/waraqa' && '$WPY' eval/run_waraqa.py --variant fp16 --threads 4 --sets kitab_hindawi misraj_dococr --limit 50 --out '$LAT/waraqa_v1_fp16'"
job lat_waraqa_v1_int8 "$LAT/waraqa_v1_int8" bash -c "cd '$BASE/waraqa' && '$WPY' eval/run_waraqa.py --variant int8 --threads 4 --sets kitab_hindawi misraj_dococr --limit 50 --out '$LAT/waraqa_v1_int8'"
job lat_tesseract_5_router "$LAT/tesseract_5_router" "$WPY" "$T/run_tesseract.py" --mode router --threads 4 --sets kitab_hindawi misraj_dococr --out "$LAT/tesseract_5_router"
job lat_tesseract_5_enlarged_24mp_router "$LAT/tesseract_5_enlarged_24mp_router" "$WPY" "$T/run_tesseract.py" --mode router --enlarge-24mp --threads 4 --sets kitab_hindawi misraj_dococr --out "$LAT/tesseract_5_enlarged_24mp_router"
state "all_done"
