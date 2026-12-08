#!/bin/bash
# Route choice in imagination (fmjepa/teleport_route.py; the user, 2026-12-07: "Ok test this leave pusht for now"):
# each frozen teleport world model predicts how often OGBench's oracle reaches the goal by the teleporter route vs the
# detour, per budget; scored against the oracles' real episodes (v2/runs/teleport_ac/experts.json). No training.
# ONE A6000 job: smoke check at tiny sizes first (all models, tables, figures; stop on failure), then the full run.
# usage: bash experiments/v2/teleport/route.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
OUT=v2/runs/teleport_route
mkdir -p "$LOG" "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
python -m py_compile fmjepa/teleport_env.py fmjepa/teleport_route.py fmjepa/teleport_route_run.py 2> "$LOG/py_compile.log" \
  || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; cleanup; exit 1; }
unset LOCAL_DATASET_DIR
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4
RUN="python -u fmjepa/teleport_route_run.py"
SM=v2/tmp/route_smoke_$1
rm -rf "$SM"
if env SMOKE=1 $RUN "$SM" > "$LOG/smoke.log" 2>&1 && [ -f "$SM/figs/route_choice.png" ] && [ -f "$SM/figs/route_curves.png" ]; then
  grep -h "starts rendered\|ready in\|\] teleport route\|\] detour\|done in" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min: $(ls "$SM/figs" "$SM/tables" | tr '\n' ' ')"
  rm -rf "$SM"
else
  grep -v "Warning\|warn(" "$LOG/smoke.log" | tail -40
  echo "SMOKE CHECK FAILED (see $LOG/smoke.log)"
  cleanup
  exit 1
fi
$RUN "$OUT" > "$LOG/route.log" 2>&1
st=$?
grep -v "Warning\|warn(\|INFO" "$LOG/route.log" | grep "starts rendered\|ready in\|\] teleport route\|\] detour\|done in\|Error\|CHECK" | head -40
cat v2/paper_data/teleport/route_choice.md 2>/dev/null
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, exit $st"
exit $st
