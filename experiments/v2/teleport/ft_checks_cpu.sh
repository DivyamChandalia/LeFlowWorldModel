#!/bin/bash
# Real-maze checks of the corrected-model actor-critics (pi1) of several arms in ONE CPU-only job, float32, exactly as
# pi0's: 40 episodes per task with the mid-training seeds at 3,750 / 7,500 / 11,250 updates, 100 per task with the final
# seeds at 15,000 (+ the imagined runs), every check in parallel; then per arm the pi0-vs-pi1 table and figure
# (fmjepa/teleport_ft.py report -> v2/paper_data/teleport/ft_ac_distill_<sf|lw>.*). Same procedure as ft_df_checks_cpu.sh.
# usage: bash experiments/v2/teleport/ft_checks_cpu.sh LOGNAME ARM:OUT:RUN [ARM:OUT:RUN ...]
#   e.g. seqflow:v2/runs/teleport_ft2_sf:AC_TA5_seqflow_lam0.16_ftdA lewm:v2/runs/teleport_ft2_lw:AC_TA5_lewm_lam0.13_ftdA
set -uo pipefail
cd "$(dirname "$0")/../../.."
NAME=$1
LOG=v2/logs/$NAME
shift
mkdir -p "$LOG"
t0=$(date +%s)
nproc > "$LOG/nproc.txt"
python -m py_compile fmjepa/teleport_ac_final.py fmjepa/teleport_ac_final_run.py fmjepa/teleport_ac.py fmjepa/teleport_ft.py \
  fmjepa/teleport_ft_run.py 2> "$LOG/py_compile.log" || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; exit 1; }
unset LOCAL_DATASET_DIR
export CUDA_VISIBLE_DEVICES="" FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train FT_DISTILL=1.0
export OMP_NUM_THREADS=3 AC_THREADS=3 AC_WORKERS=4 AC_SLOTS=12
F="python -u fmjepa/teleport_ac_final_run.py"
for spec in "$@"; do
  IFS=: read -r arm out run <<< "$spec"
  for u in 3750 7500 11250 15000; do [ -f "$out/$run/ac_$u.pt" ] || { echo "missing $out/$run/ac_$u.pt"; exit 1; }; done
done

# 0. smoke check: a mid check at tiny sizes + the report, for each arm
for spec in "$@"; do
  IFS=: read -r arm out run <<< "$spec"
  SM=v2/tmp/ftchk_smoke_${arm}_$NAME
  rm -rf "$SM"
  if env SMOKE=1 AC_MAX_STEPS=50 AC_WORKERS=2 AC_SLOTS=2 $F "$out/$run" 3750 "$SM/run" --mid > "$LOG/smoke_$arm.log" 2>&1 \
     && env SMOKE=1 FT_ARM=$arm python -u fmjepa/teleport_ft_run.py report "$SM" "$SM/run" >> "$LOG/smoke_$arm.log" 2>&1 \
     && [ -f "$SM/run/eval_3750.json" ] && ls "$SM"/tables/ft_ac*.md > /dev/null 2>&1; then
    grep -h "ready in\|eval @" "$LOG/smoke_$arm.log"
    echo "smoke check $arm passed in $(( ($(date +%s) - t0) / 60 )) min"
    rm -rf "$SM"
  else
    tail -40 "$LOG/smoke_$arm.log"
    echo "SMOKE CHECK FAILED for $arm (see $LOG/smoke_$arm.log)"
    exit 1
  fi
done

# 1. every check in parallel
fail=0
pids=""
for spec in "$@"; do
  IFS=: read -r arm out run <<< "$spec"
  for u in 3750 7500 11250; do
    $F "$out/$run" $u --mid > "$LOG/check_${arm}_$u.log" 2>&1 &
    pids="$pids $!"
  done
  $F "$out/$run" 15000 > "$LOG/check_${arm}_15000.log" 2>&1 &
  pids="$pids $!"
done
for p in $pids; do wait $p || fail=1; done
grep -H "eval @" "$LOG"/check_*.log
[ $fail -eq 0 ] || echo "a check FAILED (see $LOG/check_*.log)"

# 2. pi0 vs pi1 per arm
for spec in "$@"; do
  IFS=: read -r arm out run <<< "$spec"
  FT_ARM=$arm python -u fmjepa/teleport_ft_run.py report "$out" "$out/$run" > "$LOG/report_$arm.log" 2>&1 \
    || { fail=1; echo "report $arm FAILED"; }
  cat "$LOG/report_$arm.log" | grep "^|"
done
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
