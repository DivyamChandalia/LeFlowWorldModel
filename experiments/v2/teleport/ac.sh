#!/bin/bash
# Teleport actor-critic in imagination, LeWM vs seq-flow vs DF seq-flow (the user, 2026-12-07: "Go forward with teleport
# actor critic also choose optimal k" + "Compare it to lewm"). ONE A6000 job; design in fmjepa/teleport_ac.py:
#   0. smoke check: every mode at tiny sizes (SMOKE=1, outputs in a scratch folder, deleted after); stop on failure
#   1. K selection for seq-flow / DF (rule fixed in the code) -> v2/runs/teleport_ac/ksel.json
#      and the two oracle references (CPU only) -> v2/runs/teleport_ac/experts.json
#   2. the three actor-critics (seq-flow / DF with their chosen K) side by side on the one GPU
#   3. tables + figures -> v2/paper_data/teleport/ac_*, paper/figs/v2/teleport/ac_*
# Sizing (the user, 2026-12-07, after job chopper: "you have taken way more cpu cores than you require"): chopper held
# 30 cores / 96 GiB and used ~3 cores / 25 GiB (15 GB of it the training h5 staged in RAM), so it was cancelled (1 h 20 min
# in); this job runs on 8 cores / 16 GiB and reads the h5 from disk (only the one-off encoding at startup reads it).
# Steps 0 and 1 finished in chopper with the same code: their outputs (ksel.json, experts.json) are reused when present
# (the smoke check still runs the actor-critic and the tables). The actor-critics restart from scratch (chopper's
# partial runs are in v2/runs/teleport_ac_cancelled_chopper/, not used). 15,000 updates (the user, 2026-12-07).
# Speed (the user: "keep training fast"): world model in bf16, TF32 elsewhere, torch.compile of the predictor and the
# actor / critic with an eager fallback (teleport_ac.py Trainer._compile); compile workers 1 per process (RAM).
# Real-environment episodes render frames on the CPU exactly as the training data (software EGL, teleport_env.py):
# 3 render workers x 16 episode slots per actor-critic (48 concurrent episodes, as chopper's 6 x 8), idle between
# evaluations; 3 trainers x OMP 2 threads.
# Job franky (8 cores / 16 GiB, no compile) was cancelled 3 min in to add the compile.
# usage: bash experiments/v2/teleport/ac.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
LOG=v2/logs/$1
OUT=v2/runs/teleport_ac
mkdir -p "$LOG" "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
python -m py_compile fmjepa/teleport_env.py fmjepa/teleport_ac.py fmjepa/teleport_ac_run.py 2> "$LOG/py_compile.log" \
  || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; cleanup; exit 1; }
unset LOCAL_DATASET_DIR  # read from $STABLEWM_HOME/datasets
export TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/ac/inductor TRITON_CACHE_DIR=/tmp/compile-cache/ac/triton
export AC_SLOTS=${AC_SLOTS:-16} FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=2
AC="python -u fmjepa/teleport_ac_run.py"
LEWM=lewm:TA5_lewm_lam0.13
SF=TA5_seqflow_lam0.16
DF=TA5_dfseqflow_lam0.16
W=${AC_WORKERS:-3}

# 0. smoke check (tiny sizes; ~10 min with compiling): the LeWM and seq-flow actor-critics and the tables, plus the K
#    selection and the references when they are not reused
SM=v2/tmp/ac_smoke_$1
rm -rf "$SM"
mkdir -p "$SM"
smoke() { env SMOKE=1 AC_MAX_STEPS=50 $AC "$@" "$SM" >> "$LOG/smoke.log" 2>&1; }
ok=1
if [ -f "$OUT/ksel.json" ] && [ -f "$OUT/experts.json" ]; then
  echo "reusing $OUT/ksel.json and $OUT/experts.json (job chopper, same code): no K selection, no references"
  cp "$OUT/ksel.json" "$SM/"  # the smoke flow actor-critic reads its K from it
else
  { smoke ksel && smoke experts; } || ok=0
fi
[ $ok -eq 1 ] && { smoke train $LEWM && smoke train $SF && smoke table; } || ok=0
grep -h "compiled \[\|compile FAILED" "$LOG/smoke.log"
if [ $ok -eq 1 ]; then
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min: $(ls "$SM" | tr '\n' ' ')"
  rm -rf "$SM"
else
  tail -40 "$LOG/smoke.log"
  echo "SMOKE CHECK FAILED: stopping before the full run (see $LOG/smoke.log)"
  cleanup
  exit 1
fi

fail=0
# 1. references | K selection (skipped when their outputs exist)
PE=""
if [ ! -f "$OUT/experts.json" ]; then
  AC_WORKERS=$W $AC experts "$OUT" > "$LOG/experts.log" 2>&1 &
  PE=$!
fi
if [ ! -f "$OUT/ksel.json" ]; then
  $AC ksel "$OUT" > "$LOG/ksel.log" 2>&1 || true
  grep -v "Warning\|warn(" "$LOG/ksel.log" | tail -16
fi
python -c "import json; print('chosen K:', json.load(open('$OUT/ksel.json'))['chosen'])" 2>/dev/null
# 2. the three actor-critics (LeWM needs no K)
AC_WORKERS=$W $AC train $LEWM "$OUT" > "$LOG/ac_lewm.log" 2>&1 &
P0=$!
if [ -f "$OUT/ksel.json" ]; then
  AC_WORKERS=$W $AC train $SF "$OUT" > "$LOG/ac_seqflow.log" 2>&1 &
  P1=$!
  AC_WORKERS=$W $AC train $DF "$OUT" > "$LOG/ac_dfseqflow.log" 2>&1 &
  P2=$!
  wait $P1 || { fail=1; echo "seq-flow actor-critic FAILED (see $LOG/ac_seqflow.log)"; }
  wait $P2 || { fail=1; echo "DF actor-critic FAILED (see $LOG/ac_dfseqflow.log)"; }
else
  echo "K selection FAILED (see $LOG/ksel.log): the flow actor-critics cannot start"
  fail=1
fi
wait $P0 || { fail=1; echo "LeWM actor-critic FAILED (see $LOG/ac_lewm.log)"; }
[ -n "$PE" ] && { wait $PE || { fail=1; echo "references FAILED (see $LOG/experts.log)"; }; }
for f in experts ac_lewm ac_seqflow ac_dfseqflow; do
  [ -f "$LOG/$f.log" ] && grep -h "eval @\|expert_\|chosen K\|compiled \[\|compile FAILED" "$LOG/$f.log"
done

# 3. tables + figures (also re-renders the decision-rate training curves: LeWM's metrics were merged after job brook)
$AC table "$OUT" > "$LOG/table.log" 2>&1 || { fail=1; echo "tables / figures FAILED (see $LOG/table.log)"; }
TELE_SET=ar5 python -u fmjepa/teleport_final_figs.py > "$LOG/figs_ar5.log" 2>&1 || { fail=1; echo "ar5 figures failed"; }
cat v2/paper_data/teleport/ac_final.md 2>/dev/null
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
