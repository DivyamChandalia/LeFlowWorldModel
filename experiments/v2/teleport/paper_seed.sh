#!/bin/bash
# Fig. 1's noise seed (the user, 2026-12-10: "cherry pick a noise sample that ends up at goal"): fmjepa/teleport_gif.py
# --paper-seed redraws the paper still's flow samples (tasks 1 and 3, offline models, M = 8, K = 4) for noise seeds
# 21..120 and keeps the first with which every flow panel has a sample reaching the goal and samples on all three exits
# (the user: "make it so that all exits are sampled"; rule in paper_seed's docstring); seed 21 must reproduce
# v2/runs/teleport_gif/clip.json. Same setup as the GIF jobs (2080 Ti, float32).
# ONE GPU job: a smoke check at tiny size first (stop on failure), then the search.
# usage: FMJEPA_FP32=1 bash experiments/v2/teleport/paper_seed.sh LOGNAME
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
python -m py_compile fmjepa/teleport_gif.py fmjepa/teleport_gif_run.py 2> "$LOG/py_compile.log" \
  || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; cleanup; exit 1; }
unset LOCAL_DATASET_DIR
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4
OUT=v2/runs/teleport_gif
S1=v2/tmp/paper_seed_smoke_$1
rm -rf "$S1" && mkdir -p "$S1" && cp "$OUT/clip.json" "$S1/"
if env SMOKE=1 python -u fmjepa/teleport_gif_run.py "$S1" --paper-seed > "$LOG/smoke.log" 2>&1 \
   && ls "$S1"/clip_paper.json "$S1"/figs/imagination_goal_paper.png > /dev/null 2>&1; then
  grep -h "^\[\|seeds passing\|noise seed" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min"
  rm -rf "$S1"
else
  grep -v "Warning\|warn(" "$LOG/smoke.log" | tail -30
  echo "SMOKE CHECK FAILED"
  cleanup
  exit 1
fi
python -u fmjepa/teleport_gif_run.py "$OUT" --paper-seed > "$LOG/paper_seed.log" 2>&1
g=$?
grep -h "^\[\|seeds passing\|noise seed\|Error\|error" "$LOG/paper_seed.log"
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, exit $g"
exit $g
