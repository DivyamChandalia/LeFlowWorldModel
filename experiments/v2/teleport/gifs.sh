#!/bin/bash
# Imagination GIFs with the goal, before and after round 1 of real-data correction (fmjepa/teleport_gif.py; the user,
# 2026-12-08: "can we get new gifs with the finetuned models casue in the current gifs its going through the walls",
# "also show the goal in the gif"), and the drift / wall analysis of the corrected models (fmjepa/teleport_drift.py
# with DRIFT_MODELS=corrected: same windows and seeds as job ohara, outputs *_ft).
# ONE GPU job: smoke checks of both at tiny sizes first (stop on failure), then both in full.
# GIF_ONLY=1: the GIFs only (no drift analysis). GIF_OUT: output folder of the GIF data (default v2/runs/teleport_gif).
# usage: bash experiments/v2/teleport/gifs.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
mkdir -p "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
python -m py_compile fmjepa/teleport_gif.py fmjepa/teleport_gif_run.py fmjepa/teleport_drift.py 2> "$LOG/py_compile.log" \
  || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; cleanup; exit 1; }
unset LOCAL_DATASET_DIR
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4
S1=v2/tmp/gif_smoke_$1
S2=v2/tmp/drift_ft_smoke_$1
rm -rf "$S1" "$S2"
GIF_OUT=${GIF_OUT:-v2/runs/teleport_gif}
drift_smoke() {
  [ "${GIF_ONLY:-0}" = 1 ] && return 0
  env SMOKE=1 DRIFT_MODELS=corrected python -u fmjepa/teleport_drift.py "$S2" > "$LOG/smoke_drift.log" 2>&1 \
    && ls "$S2"/figs/imagination_k4_*_ft.gif "$S2"/tables/drift_summary_ft.md > /dev/null 2>&1
}
if env SMOKE=1 python -u fmjepa/teleport_gif_run.py "$S1" > "$LOG/smoke_gif.log" 2>&1 \
   && ls "$S1"/figs/imagination_goal_ft.gif "$S1"/figs/imagination_goal_compare.png > /dev/null 2>&1 \
   && drift_smoke; then
  grep -h "clip:\|^\[" "$LOG/smoke_gif.log"
  echo "smoke checks passed in $(( ($(date +%s) - t0) / 60 )) min"
  rm -rf "$S1" "$S2"
else
  for f in "$LOG"/smoke_*.log; do echo "== $f"; grep -v "Warning\|warn(" "$f" | tail -30; done
  echo "SMOKE CHECK FAILED"
  cleanup
  exit 1
fi
python -u fmjepa/teleport_gif_run.py "$GIF_OUT" > "$LOG/gif.log" 2>&1
g=$?
grep -h "clip\|^\[\|done in" "$LOG/gif.log"
d=0
if [ "${GIF_ONLY:-0}" != 1 ]; then
  DRIFT_MODELS=corrected python -u fmjepa/teleport_drift.py v2/runs/teleport_drift_ft > "$LOG/drift_ft.log" 2>&1
  d=$?
fi
grep -v "Warning\|warn(\|INFO" "$LOG/drift_ft.log" | grep "simulator\|sets:\|\] \|done in" | head -40
for f in drift_summary drift_summary_ft; do echo "== $f"; grep "wall\|^| model" v2/paper_data/teleport/$f.md | head -12; done
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, gif exit $g, drift exit $d"
[ $g -eq 0 ] && [ $d -eq 0 ]
