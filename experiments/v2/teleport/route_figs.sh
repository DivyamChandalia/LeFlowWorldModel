#!/bin/bash
# Re-analysis of job syrup-village's saved rollouts (v2/runs/teleport_route/route.json), CPU only, no models (the user,
# 2026-12-07: "Yeah" to (1) the route_choice figure fix (legend over the bars; prediction-error panel added) and (2) the
# POST-HOC discounted-success route choice, fmjepa/teleport_route.py discounted()).
# Smoke check first: the same code at tiny bootstrap sizes on a copy of route.json (stop on failure).
# usage: bash experiments/v2/teleport/route_figs.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
OUT=v2/runs/teleport_route
mkdir -p "$LOG"
t0=$(date +%s)
python -m py_compile fmjepa/teleport_route.py fmjepa/teleport_route_run.py 2> "$LOG/py_compile.log" \
  || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; exit 1; }
export CUDA_VISIBLE_DEVICES="" FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=2
RUN="python -u fmjepa/teleport_route_run.py"
SM=v2/tmp/route_figs_smoke_$1
rm -rf "$SM"
mkdir -p "$SM"
cp "$OUT/route.json" "$SM/"
if env SMOKE=1 $RUN "$SM" --figs-only > "$LOG/smoke.log" 2>&1 && [ -f "$SM/figs/route_discounted.png" ] \
   && [ -f "$SM/figs/route_choice.png" ] && [ -f "$SM/tables/route_discounted.md" ]; then
  echo "smoke check passed: $(ls "$SM/figs" "$SM/tables" | tr '\n' ' ')"
  rm -rf "$SM"
else
  grep -v "Warning\|warn(" "$LOG/smoke.log" | tail -40
  echo "SMOKE CHECK FAILED (see $LOG/smoke.log)"
  exit 1
fi
$RUN "$OUT" --figs-only > "$LOG/route_figs.log" 2>&1
st=$?
grep -v "Warning\|warn(" "$LOG/route_figs.log" | tail -80
echo "done in $(( ($(date +%s) - t0) / 60 )) min, exit $st"
exit $st
