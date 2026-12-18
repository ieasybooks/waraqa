#!/usr/bin/env bash
# Stage 3B resume on main-pc: finish nuqta_4b_as_given (2,150/2,262 done), then run qari_040.
# Waits for the GPU and CPU to be quiet first (another job's Remotion render was using both),
# so the per-row timings are not contended. Output goes to log files only (the first run died
# with BrokenPipeError when its controlling session went away).
set -u
BASE="${WARAQA_EVAL_ROOT:?set WARAQA_EVAL_ROOT to the evaluation working directory}"
cd "$BASE" || exit 1
export HF_HOME="$BASE/hf_cache" HF_HUB_OFFLINE=1
PY="$BASE/venv_gpu/bin/python"
LOG="$BASE/runs/stage3b_resume.log"
LOADLOG="$BASE/runs/stage3b_host_load.tsv"
STATE="$BASE/runs/stage3b_resume.state"

say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
state() { echo "$*" > "$STATE"; say "STATE $*"; }

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }

# Quiet = 10 straight minutes with no Remotion/headless Chrome, GPU memory < 1500 MiB, load1 < 6.
wait_quiet() {
  local ok=0 used load
  state "waiting_for_quiet $1"
  while [ "$ok" -lt 20 ]; do
    used=$(gpu_used); load=$(cut -d' ' -f1 /proc/loadavg)
    if pgrep -f 'remotion render|chrome-headless-shell' >/dev/null; then
      ok=0
    elif [ "${used:-99999}" -lt 1500 ] && awk -v l="$load" 'BEGIN{exit !(l < 6)}'; then
      ok=$((ok + 1))
    else
      ok=0
    fi
    sleep 30
  done
  say "quiet for 10 min (gpu_used=${used} MiB, load1=${load})"
}

# Sidecar: every 15 s log time, load, GPU use and finished row count, so rows can be matched to load later.
start_sidecar() {
  local out="$1"
  (
    [ -s "$LOADLOG" ] || printf 'utc\trun\tload1\tgpu_util\tgpu_mem_mib\trows\tforeign_render\n' > "$LOADLOG"
    while true; do
      rows=$(cat "$out"/*.jsonl 2>/dev/null | wc -l)
      g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
      fr=0; pgrep -f 'remotion render|chrome-headless-shell' >/dev/null && fr=1
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$(basename "$out")" \
        "$(cut -d' ' -f1 /proc/loadavg)" "${g%%,*}" "${g##*,}" "$rows" "$fr" >> "$LOADLOG"
      sleep 15
    done
  ) &
  SIDECAR=$!
}

run_status() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$1/run_config.json" 2>/dev/null; }

# run_job NAME OUTDIR CMD... ; retries only after a clean GPU abort (OOM / CUDA error).
run_job() {
  local name="$1" out="$2"; shift 2
  local attempt st rc
  for attempt in 1 2 3; do
    wait_quiet "$name"
    state "running $name attempt=$attempt"
    start_sidecar "$out"
    "$@" >> "$LOG" 2>&1 < /dev/null
    rc=$?
    kill "$SIDECAR" 2>/dev/null; wait "$SIDECAR" 2>/dev/null
    st=$(run_status "$out")
    say "$name exited rc=$rc status=$st"
    case "$st" in
      complete) state "done $name"; return 0 ;;
      aborted_oom|aborted_cuda_error) say "$name GPU abort, will wait and resume" ;;
      *) state "failed $name rc=$rc status=$st"; return 1 ;;
    esac
  done
  state "failed $name after 3 attempts"
  return 1
}

say "stage3b resume launcher started (pid $$)"
run_job nuqta_4b_as_given "$BASE/runs/nuqta_4b_as_given" \
  "$PY" "$BASE/tools/run_nuqta_gpu.py" --model nuqta-4b --variant as-given \
  --sets kitab_printed mixed turath --out "$BASE/runs/nuqta_4b_as_given" || exit 1
run_job qari_040 "$BASE/runs/qari_040" \
  "$PY" "$BASE/tools/run_qari_gpu.py" \
  --sets kitab_printed mixed turath --out "$BASE/runs/qari_040" || exit 1
state "all_done"
