#!/bin/bash
# Pixel decoders on the frozen encoders and the imagination GIFs with the real and imagined camera view under each maze
# (fmjepa/teleport_view.py; the user, 2026-12-08: "train a decoder head on the frozen encoders and then add that below
# the maze to show what the agent sees in imagination", on a 2080 Ti). ONE GPU job (2080 Ti, float32 via FMJEPA_FP32=1):
# smoke check at tiny sizes first (stop on failure), then the full run.
# Outputs: paper/figs/v2/teleport/imagination_views4b{,_ft}.gif, decoder_check.png, v2/runs/teleport_view/view.json.
# usage: bash experiments/v2/teleport/view.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
mkdir -p "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
# VRAM holder (Falcon's VRAM floor): it grows only when use is > 4 GiB below its target, so small GPUs need a higher target
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print int($1 / 1024)}')
if [ "$VRAM_GB" -lt 20 ]; then HOLD_ARGS="0.5 4 4 0"; else HOLD_ARGS="0.25 8 8 0"; fi
python -u v2/tools/vram_hold.py $HOLD_ARGS > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
python -m py_compile fmjepa/teleport_view.py fmjepa/teleport_view_run.py fmjepa/teleport_env.py fmjepa/teleport_gif.py \
  2> "$LOG/py_compile.log" || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; cleanup; exit 1; }
unset LOCAL_DATASET_DIR
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4
S=v2/tmp/view_smoke_$1
rm -rf "$S"
if env SMOKE=1 python -u fmjepa/teleport_view_run.py "$S" > "$LOG/smoke.log" 2>&1 \
   && ls "$S"/figs/imagination_views4b_ft.gif > /dev/null 2>&1; then
  grep -h "clip \|decoder data\|held-out\|shown sample\|wrote" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min"
  rm -rf "$S"
else
  grep -v "Warning\|warn(" "$LOG/smoke.log" | tail -40
  echo "SMOKE CHECK FAILED"
  cleanup
  exit 1
fi
python -u fmjepa/teleport_view_run.py v2/runs/teleport_view > "$LOG/view.log" 2>&1  # VIEW_REUSE_DECODERS=1: load the saved decoders
r=$?
grep -h "clip \|decoder data\|\[decoder\|shown sample\|wrote\|done in" "$LOG/view.log"
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, exit $r"
exit $r
