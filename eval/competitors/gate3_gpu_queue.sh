#!/usr/bin/env bash
# Gate 3 follow-up GPU queue on main-pc (detached; logs only).
#  1. Latency track: every GPU config on the same 100 IDs (kitab_hindawi[:50] + misraj_dococr[:50]),
#     back to back on an idle host, so GPU speed is measured under one set of conditions.
#  2. Sensitivity runs through tools/diag_wrap.py (runner files untouched):
#     Nuqta as-given on the 31 KITAB out-of-scope images that "recommended" enlarges,
#     Qari with Nuqta's 2.4 MP page enlargement on kitab_hindawi,
#     Qari without the external 2.4 MP cap on the 202 pages that cap shrank (smallest first).
set -u
BASE="${WARAQA_EVAL_ROOT:?set WARAQA_EVAL_ROOT to the evaluation working directory}"
T="$BASE/tools"
cd "$BASE" || exit 1
export HF_HOME="$BASE/hf_cache" HF_HUB_OFFLINE=1
PY="$BASE/venv_gpu/bin/python"
LOG="$BASE/runs/gate3_queue.log"
LOADLOG="$BASE/runs/gate3_host_load.tsv"
STATE="$BASE/runs/gate3_queue.state"
LAT="$BASE/runs/latency_v1"
SENS="$BASE/runs/sens_v1"
mkdir -p "$LAT" "$SENS"

say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
state() { echo "$*" > "$STATE"; say "STATE $*"; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
foreign() { pgrep -f 'remotion render|chrome-headless-shell' >/dev/null; }
quiet_now() {
  local used load
  used=$(gpu_used); load=$(cut -d' ' -f1 /proc/loadavg)
  ! foreign && [ "${used:-99999}" -lt 1500 ] && awk -v l="$load" 'BEGIN{exit !(l < 6)}'
}
# Full wait: 10 straight minutes of quiet.
wait_quiet() {
  local ok=0
  state "waiting_for_quiet $1"
  while [ "$ok" -lt 20 ]; do
    if quiet_now; then ok=$((ok + 1)); else ok=0; fi
    sleep 30
  done
  say "quiet for 10 min before $1"
}
# Between back-to-back jobs: start right away if the host is quiet now, else do the full wait.
ensure_quiet() { if ! quiet_now; then wait_quiet "$1"; fi; }

start_sidecar() {
  local out="$1"
  (
    [ -s "$LOADLOG" ] || printf 'utc\trun\tload1\tgpu_util\tgpu_mem_mib\trows\tforeign_render\n' > "$LOADLOG"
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

run_status() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$1/run_config.json" 2>/dev/null; }

# job NAME OUTDIR CMD...  (no retries: a diagnostic that OOMs is itself the result)
job() {
  local name="$1" out="$2"; shift 2
  ensure_quiet "$name"
  state "running $name"
  start_sidecar "$out"
  "$@" >> "$LOG" 2>&1 < /dev/null
  local rc=$?
  kill "$SIDECAR" 2>/dev/null; wait "$SIDECAR" 2>/dev/null
  say "$name exited rc=$rc status=$(run_status "$out")"
}

say "gate3 queue started (pid $$)"
wait_quiet start

SUB=(--limit 50 --sets kitab_hindawi misraj_dococr)
job lat_nuqta_08b_recommended "$LAT/nuqta_08b_recommended" "$PY" "$T/run_nuqta_gpu.py" --model nuqta-0.8b --variant recommended "${SUB[@]}" --out "$LAT/nuqta_08b_recommended"
job lat_nuqta_08b_as_given    "$LAT/nuqta_08b_as_given"    "$PY" "$T/run_nuqta_gpu.py" --model nuqta-0.8b --variant as-given    "${SUB[@]}" --out "$LAT/nuqta_08b_as_given"
job lat_nuqta_4b_recommended  "$LAT/nuqta_4b_recommended"  "$PY" "$T/run_nuqta_gpu.py" --model nuqta-4b   --variant recommended "${SUB[@]}" --out "$LAT/nuqta_4b_recommended"
job lat_nuqta_4b_as_given     "$LAT/nuqta_4b_as_given"     "$PY" "$T/run_nuqta_gpu.py" --model nuqta-4b   --variant as-given    "${SUB[@]}" --out "$LAT/nuqta_4b_as_given"
job lat_qari_040              "$LAT/qari_040"              "$PY" "$T/run_qari_gpu.py" "${SUB[@]}" --out "$LAT/qari_040"

job sens_nuqta_08b_as_given_oos_upsized "$SENS/nuqta_08b_as_given_oos_upsized" \
  "$PY" "$T/diag_wrap.py" --runner run_nuqta_gpu.py --ids-file "$T/ids_oos_upsized.tsv" \
  --purpose "Nuqta-0.8B as-given on the 31 KITAB OOS images the recommended rule enlarges (upstream Hindawi-only config)" \
  -- --model nuqta-0.8b --variant as-given --sets kitab_oos --out "$SENS/nuqta_08b_as_given_oos_upsized"
job sens_nuqta_4b_as_given_oos_upsized "$SENS/nuqta_4b_as_given_oos_upsized" \
  "$PY" "$T/diag_wrap.py" --runner run_nuqta_gpu.py --ids-file "$T/ids_oos_upsized.tsv" \
  --purpose "Nuqta-4B as-given on the 31 KITAB OOS images the recommended rule enlarges (upstream Hindawi-only config)" \
  -- --model nuqta-4b --variant as-given --sets kitab_oos --out "$SENS/nuqta_4b_as_given_oos_upsized"
job sens_qari_enlarged_hindawi "$SENS/qari_enlarged_hindawi" \
  "$PY" "$T/diag_wrap.py" --runner run_qari_gpu.py --prep enlarge \
  --purpose "Qari with Nuqta's 2.4 MP page enlargement on kitab_hindawi (same rule as tesseract_5_enlarged_24mp)" \
  -- --sets kitab_hindawi --out "$SENS/qari_enlarged_hindawi"
job sens_qari_uncapped_pdf2md "$SENS/qari_uncapped_pdf2md" \
  "$PY" "$T/diag_wrap.py" --runner run_qari_gpu.py --prep identity --sort-by-area --ids-file "$T/ids_qari_down_pdf2md.tsv" \
  --purpose "Qari without the external 2.4 MP cap on the 57 PDF2MD pages it shrank (processor limit 16.7 MP still applies)" \
  -- --sets kitab_pdf2md_reviewed --out "$SENS/qari_uncapped_pdf2md"
job sens_qari_uncapped_misraj "$SENS/qari_uncapped_misraj" \
  "$PY" "$T/diag_wrap.py" --runner run_qari_gpu.py --prep identity --sort-by-area --ids-file "$T/ids_qari_down_misraj.tsv" \
  --purpose "Qari without the external 2.4 MP cap on the 145 Misraj pages it shrank (processor limit 16.7 MP still applies)" \
  -- --sets misraj_dococr --out "$SENS/qari_uncapped_misraj"
state "all_done"
