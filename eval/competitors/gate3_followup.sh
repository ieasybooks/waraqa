#!/usr/bin/env bash
# Re-run the two Nuqta OOS sensitivity jobs (wrapper fix) after the CPU latency queue finishes.
set -u
BASE="${WARAQA_EVAL_ROOT:?set WARAQA_EVAL_ROOT to the evaluation working directory}"
T="$BASE/tools"
cd "$BASE" || exit 1
export HF_HOME="$BASE/hf_cache" HF_HUB_OFFLINE=1
PY="$BASE/venv_gpu/bin/python"
LOG="$BASE/runs/gate3_followup.log"
STATE="$BASE/runs/gate3_followup.state"
SENS="$BASE/runs/sens_v1"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
state() { echo "$*" > "$STATE"; say "STATE $*"; }
state "waiting_for_cpu_latency"
until [ "$(cat "$BASE/runs/gate3_cpu_latency.state" 2>/dev/null)" = "all_done" ]; do sleep 60; done
for m in 08b 4b; do
  out="$SENS/nuqta_${m}_as_given_oos_upsized"
  if [ -d "$out" ] && ! ls "$out"/*.jsonl >/dev/null 2>&1; then rm -rf "$out"; fi
  model="nuqta-0.8b"; [ "$m" = "4b" ] && model="nuqta-4b"
  state "running sens_nuqta_${m}_as_given_oos_upsized"
  "$PY" "$T/diag_wrap.py" --runner run_nuqta_gpu.py --ids-file "$T/ids_oos_upsized.tsv" \
    --purpose "Nuqta as-given on the 31 KITAB OOS images the recommended rule enlarges (upstream Hindawi-only config)" \
    -- --model "$model" --variant as-given --sets kitab_oos --out "$out" >> "$LOG" 2>&1 < /dev/null
  say "sens_nuqta_${m}_as_given_oos_upsized exited rc=$?"
done
state "all_done"
