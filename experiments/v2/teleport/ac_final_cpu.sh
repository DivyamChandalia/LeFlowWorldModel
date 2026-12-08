#!/bin/bash
# 500-episode final checks of the five teleport actor-critics, in ONE CPU-only job, float32 (the user, 2026-12-07:
# "Cancel, checks in CPU job" after foosha's A6000 sat at ~0% GPU during its final checks). Policies at 15,000 updates:
#   LeWM, seq-flow K=2, DF K=2 (job foosha; foosha was cancelled during the flows' final checks, after LeWM's)
#   seq-flow K=4, DF K=4 (job cocoyasi, which skipped its final checks: AC_FINAL_EVAL=0)
# Each: fmjepa/teleport_ac_final.py (100 episodes per task, the final seeds, + imagined runs), all five in parallel,
# 4 render workers x 12 episode slots + 3 torch threads each. LeWM's A6000 (bf16) final check from foosha is kept as
# a6000_bf16_eval_15000.json next to the CPU one (a cross-check of the device / precision).
# Then the tables + figures (teleport_ac table) and the decision-rate training curves (foosha's last step).
# The user, 2026-12-07: "You can run the k2 checks now only right": the K=2 policies (LeWM, seq-flow, DF) are checked in
# a first CPU job while cocoyasi trains; the K=4 ones in a second after it. RUN arguments pick the run folders (default all 5).
# usage: bash experiments/v2/teleport/ac_final_cpu.sh LOGNAME [RUN ...]
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
OUT=v2/runs/teleport_ac
mkdir -p "$LOG"
t0=$(date +%s)
nproc > "$LOG/nproc.txt"
python -m py_compile fmjepa/teleport_ac_final.py fmjepa/teleport_ac_final_run.py fmjepa/teleport_ac.py fmjepa/teleport_drift.py 2> "$LOG/py_compile.log" \
  || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; exit 1; }
unset LOCAL_DATASET_DIR  # read from $STABLEWM_HOME/datasets
export CUDA_VISIBLE_DEVICES="" FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train
export OMP_NUM_THREADS=3 AC_THREADS=3 AC_WORKERS=4 AC_SLOTS=12
F="python -u fmjepa/teleport_ac_final_run.py"
shift
RUNS="${*:-AC_TA5_lewm_lam0.13 AC_TA5_seqflow_lam0.16 AC_TA5_dfseqflow_lam0.16 AC_TA5_seqflow_lam0.16_K4 AC_TA5_dfseqflow_lam0.16_K4}"
SMR=${RUNS##* }  # the smoke check uses the last run given
echo "final checks: $RUNS"
for r in $RUNS; do [ -f "$OUT/$r/ac_15000.pt" ] || { echo "missing $OUT/$r/ac_15000.pt"; exit 1; }; done

# 0. smoke check: one policy at tiny sizes (SMOKE=1: 2 episodes per task, 50 env steps) + the tables on it
SM=v2/tmp/acfinal_smoke_$1
rm -rf "$SM"
if env SMOKE=1 AC_MAX_STEPS=50 AC_WORKERS=2 AC_SLOTS=2 $F "$OUT/$SMR" 15000 "$SM/$SMR" \
     > "$LOG/smoke.log" 2>&1 && env SMOKE=1 python -u fmjepa/teleport_ac_run.py table "$SM" >> "$LOG/smoke.log" 2>&1 \
   && [ -f "$SM/$SMR/eval_15000.json" ] && [ -f "$SM/tables/ac_final.md" ]; then
  grep -h "ready in\|eval @" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min"
  rm -rf "$SM"
else
  tail -40 "$LOG/smoke.log"
  echo "SMOKE CHECK FAILED (see $LOG/smoke.log)"
  exit 1
fi

# 1. keep LeWM's A6000 final check; the CPU checks in parallel
L=$OUT/AC_TA5_lewm_lam0.13
if [ -f "$L/eval_15000.json" ] && ! grep -q '"device"' "$L/eval_15000.json" && [ ! -f "$L/a6000_bf16_eval_15000.json" ]; then
  mv "$L/eval_15000.json" "$L/a6000_bf16_eval_15000.json"
fi
fail=0
pids=""
for r in $RUNS; do
  $F "$OUT/$r" 15000 > "$LOG/final_$r.log" 2>&1 &
  pids="$pids $!"
done
for p in $pids; do wait $p || fail=1; done
for r in $RUNS; do echo "$r: $(grep -h "ready in\|eval @" "$LOG/final_$r.log" | tr '\n' ' ')"; done
[ $fail -eq 0 ] || echo "a final check FAILED (see $LOG/final_*.log)"

# 2. tables + figures, and the decision-rate training curves (re-rendered with LeWM's merged metrics)
python -u fmjepa/teleport_ac_run.py table "$OUT" > "$LOG/table.log" 2>&1 || { fail=1; echo "tables / figures FAILED (see $LOG/table.log)"; }
TELE_SET=ar5 python -u fmjepa/teleport_final_figs.py > "$LOG/figs_ar5.log" 2>&1 || { fail=1; echo "ar5 figures failed"; }
# the drift figures from job ohara's drift.json, re-drawn with the fixed layout (log scale for drift_true, label of drift_wallpush)
if [ -f v2/runs/teleport_drift/drift.json ]; then
  python -u fmjepa/teleport_drift.py v2/runs/teleport_drift --figs-only > "$LOG/drift_figs.log" 2>&1 || { fail=1; echo "drift figures FAILED (see $LOG/drift_figs.log)"; }
fi
cat v2/paper_data/teleport/ac_final.md 2>/dev/null
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
