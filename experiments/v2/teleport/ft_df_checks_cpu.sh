#!/bin/bash
# Real-maze checks of pi1 (DF actor-critic trained in the real-data-corrected model, job ft_df.sh), CPU only, float32,
# exactly as pi0's: 40 episodes per task with the mid-training seeds at 3,750 / 7,500 / 11,250 updates, 100 per task
# with the final seeds at 15,000 (+ the imagined runs), all four in parallel; then the pi0-vs-pi1 table and figure
# (fmjepa/teleport_ft.py report -> v2/paper_data/teleport/ft_ac.*, paper/figs/v2/teleport/ft_ac.*).
# usage: [FT_OUT=v2/runs/teleport_ft2 FT_DISTILL=1.0] bash experiments/v2/teleport/ft_df_checks_cpu.sh LOGNAME RUN
#   (RUN = AC_TA5_dfseqflow_lam0.16_ft[d]{A,B}; FT_OUT = the pilot round's output folder, default round 1's)
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
FT_OUT=${FT_OUT:-v2/runs/teleport_ft}
RUN=$FT_OUT/$2
mkdir -p "$LOG"
t0=$(date +%s)
nproc > "$LOG/nproc.txt"
python -m py_compile fmjepa/teleport_ac_final.py fmjepa/teleport_ac_final_run.py fmjepa/teleport_ac.py fmjepa/teleport_ft.py \
  fmjepa/teleport_ft_run.py 2> "$LOG/py_compile.log" || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; exit 1; }
unset LOCAL_DATASET_DIR
export CUDA_VISIBLE_DEVICES="" FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train
export OMP_NUM_THREADS=3 AC_THREADS=3 AC_WORKERS=4 AC_SLOTS=12
F="python -u fmjepa/teleport_ac_final_run.py"
for u in 3750 7500 11250 15000; do [ -f "$RUN/ac_$u.pt" ] || { echo "missing $RUN/ac_$u.pt"; exit 1; }; done

# 0. smoke check: a mid check at tiny sizes + the report on it
SM=v2/tmp/ftchk_smoke_$1
rm -rf "$SM"
if env SMOKE=1 AC_MAX_STEPS=50 AC_WORKERS=2 AC_SLOTS=2 $F "$RUN" 3750 "$SM/run" --mid > "$LOG/smoke.log" 2>&1 \
   && env SMOKE=1 python -u fmjepa/teleport_ft_run.py report "$SM" "$SM/run" >> "$LOG/smoke.log" 2>&1 \
   && [ -f "$SM/run/eval_3750.json" ] && ls "$SM"/tables/ft_ac*.md > /dev/null 2>&1; then  # ft_ac[_distill].md
  grep -h "ready in\|eval @" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min"
  rm -rf "$SM"
else
  tail -40 "$LOG/smoke.log"
  echo "SMOKE CHECK FAILED (see $LOG/smoke.log)"
  exit 1
fi

# 1. the four checks in parallel
fail=0
pids=""
for u in 3750 7500 11250; do
  $F "$RUN" $u --mid > "$LOG/check_$u.log" 2>&1 &
  pids="$pids $!"
done
$F "$RUN" 15000 > "$LOG/check_15000.log" 2>&1 &
pids="$pids $!"
for p in $pids; do wait $p || fail=1; done
grep -h "eval @" "$LOG"/check_*.log
[ $fail -eq 0 ] || echo "a check FAILED (see $LOG/check_*.log)"

# 2. pi0 vs pi1
python -u fmjepa/teleport_ft_run.py report "$FT_OUT" "$RUN" > "$LOG/report.log" 2>&1 || { fail=1; echo "report FAILED"; }
cat "$LOG/report.log"
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
