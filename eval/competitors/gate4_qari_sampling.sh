#!/usr/bin/env bash
# Gate 4 extra check: Qari-0.4.0 on all 2,262 headline items with its model card's sampling settings
# (base generation_config.json; per-item seeds), via tools/diag_wrap.py --generation-config.
set -u
BASE="${WARAQA_EVAL_ROOT:?set WARAQA_EVAL_ROOT to the evaluation working directory}"
T="$BASE/tools"
cd "$BASE" || exit 1
export HF_HOME="$BASE/hf_cache" HF_HUB_OFFLINE=1
PY="$BASE/venv_gpu/bin/python"
LOG="$BASE/runs/gate4_qari_sampling.log"
LOADLOG="$BASE/runs/gate4_host_load.tsv"
STATE="$BASE/runs/gate4_qari_sampling.state"
OUT="$BASE/runs/sens_v1/qari_card_sampling"
GC=$(ls "$BASE"/hf_cache/hub/models--unsloth--Qwen3-VL-4B-Instruct/snapshots/*/generation_config.json)
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
state() { echo "$*" > "$STATE"; say "STATE $*"; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
foreign() { pgrep -f 'remotion render|chrome-headless-shell|ms-playwright|ffmpeg' >/dev/null; }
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
start_sidecar() {
  (
    [ -s "$LOADLOG" ] || printf 'utc\trun\tload1\tgpu_util\tgpu_mem_mib\trows\tforeign_render\n' > "$LOADLOG"
    while true; do
      rows=$(cat "$OUT"/*.jsonl 2>/dev/null | wc -l)
      g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
      fr=0; foreign && fr=1
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "qari_card_sampling" \
        "$(cut -d' ' -f1 /proc/loadavg)" "${g%%,*}" "${g##*,}" "$rows" "$fr" >> "$LOADLOG"
      sleep 15
    done
  ) &
  SIDECAR=$!
}
st() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$OUT/run_config.json" 2>/dev/null; }
say "launcher started (pid $$)"
for attempt in 1 2 3 4 5; do
  wait_quiet "qari_card_sampling attempt=$attempt"
  state "running qari_card_sampling attempt=$attempt"
  start_sidecar
  "$PY" "$T/diag_wrap.py" --runner run_qari_gpu.py --generation-config "$GC" --seed 0 \
    --purpose "Qari-0.4.0 with its card's sampling settings (base generation_config.json), all headline items" \
    -- --sets kitab_printed mixed turath --out "$OUT" >> "$LOG" 2>&1 < /dev/null
  rc=$?
  kill "$SIDECAR" 2>/dev/null; wait "$SIDECAR" 2>/dev/null
  s=$(st); say "exited rc=$rc status=$s"
  case "$s" in
    complete) state "done"; exit 0 ;;
    aborted_oom|aborted_cuda_error|aborted) say "GPU abort, waiting to resume" ;;
    *) state "failed rc=$rc status=$s"; exit 1 ;;
  esac
done
state "failed after 5 attempts"
