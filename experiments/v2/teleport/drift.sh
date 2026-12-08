#!/bin/bash
# Open-loop drift / artifacts of the teleport world models + the imagination GIFs (fmjepa/teleport_drift.py; the user,
# 2026-12-07: DF "helping with open loop drifts and reduced artifacting due to training with noisy context", analyses:
# long open-loop drift, artifacts along rollouts, off-data actions; one GIF per model at K=4 for the README).
# ONE A6000 job: smoke check at tiny sizes first (stop on failure), then the full analysis.
# usage: bash experiments/v2/teleport/drift.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
OUT=${DRIFT_OUT:-v2/runs/teleport_drift}  # DRIFT_MODELS=corrected DRIFT_OUT=v2/runs/teleport_drift_ft: round 1's corrected models
mkdir -p "$LOG" "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
python -m py_compile fmjepa/teleport_drift.py 2> "$LOG/py_compile.log" || { cat "$LOG/py_compile.log"; cleanup; exit 1; }
unset LOCAL_DATASET_DIR
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4
SM=v2/tmp/drift_smoke_$1
rm -rf "$SM"
if env SMOKE=1 python -u fmjepa/teleport_drift.py "$SM" > "$LOG/smoke.log" 2>&1 && ls "$SM"/figs/imagination_k4_*.gif > /dev/null 2>&1; then
  grep -h "simulator check\|sets:\|done in" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min: $(ls "$SM/figs" | tr '\n' ' ')"
  rm -rf "$SM"
else
  grep -v "Warning\|warn(" "$LOG/smoke.log" | tail -40
  echo "SMOKE CHECK FAILED (see $LOG/smoke.log)"
  cleanup
  exit 1
fi
python -u fmjepa/teleport_drift.py "$OUT" > "$LOG/drift.log" 2>&1
st=$?
grep -v "Warning\|warn(\|INFO" "$LOG/drift.log" | grep "simulator\|sets:\|\] \|done in" | head -60
cat v2/paper_data/teleport/drift_summary.md 2>/dev/null | head -40
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, exit $st"
exit $st
