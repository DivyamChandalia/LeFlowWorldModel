#!/bin/bash
# Teleport actor-critic with a higher K for the flow models (the user, 2026-12-07, after job foosha: "I think we should
# test higher k first"; K = 4 chosen, "use 16 cores", "i think 500 episode check can run on 2080tis").
# ONE A6000 job, 16 cores: seq-flow and DF seq-flow actor-critics with K = $1 Euler steps per imagined prediction
# (AC_K; everything else as job foosha: 15,000 updates, same seeds, same real-maze checks at 3,750 / 7,500 / 11,250).
# LeWM needs no K: its run from foosha is reused. Outputs: v2/runs/teleport_ac/AC_TA5_*seqflow_lam0.16_K$1/.
#   - no 500-episode final check here (AC_FINAL_EVAL=0): it runs in a separate 2080 Ti job for all policies, so this
#     A6000 never idles at the end; actor / critic checkpoints every 1,250 updates (AC_CKPT_EVERY) for that job
#   - the DF run starts STAGGER s (default 20 min) after seq-flow, so their CPU-bound real-maze checks (frame rendering)
#     do not coincide: one run is always training on the GPU (foosha's simultaneous checks raised eviction warnings)
#   - 6 render workers x 8 episode slots per run (16 cores: the check of one run + the other run's training)
# usage: bash experiments/v2/teleport/ac_k.sh K LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
K=$1
LOG=v2/logs/$2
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
export AC_K=$K AC_FINAL_EVAL=0 AC_CKPT_EVERY=1250 AC_WORKERS=6 AC_SLOTS=8
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4
AC="python -u fmjepa/teleport_ac_run.py"
SF=TA5_seqflow_lam0.16
DF=TA5_dfseqflow_lam0.16

# 0. smoke check (tiny sizes): the seq-flow actor-critic with the K override, and the tables
SM=v2/tmp/ac_smoke_$2
rm -rf "$SM"
mkdir -p "$SM"
smoke() { env SMOKE=1 AC_MAX_STEPS=50 AC_WORKERS=2 AC_SLOTS=2 $AC "$@" "$SM" >> "$LOG/smoke.log" 2>&1; }
if smoke train $SF && smoke table && [ -d "$SM/AC_${SF}_K$K" ]; then
  grep -h "compiled \[\|compile FAILED" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min: $(ls "$SM" | tr '\n' ' ')"
  rm -rf "$SM"
else
  tail -40 "$LOG/smoke.log"
  echo "SMOKE CHECK FAILED: stopping before the full run (see $LOG/smoke.log)"
  cleanup
  exit 1
fi

# 1. the two actor-critics, DF started STAGGER s later
fail=0
$AC train $SF "$OUT" > "$LOG/ac_seqflow_K$K.log" 2>&1 &
P1=$!
sleep "${STAGGER:-1200}"
$AC train $DF "$OUT" > "$LOG/ac_dfseqflow_K$K.log" 2>&1 &
P2=$!
wait $P1 || { fail=1; echo "seq-flow K=$K actor-critic FAILED (see $LOG/ac_seqflow_K$K.log)"; }
wait $P2 || { fail=1; echo "DF K=$K actor-critic FAILED (see $LOG/ac_dfseqflow_K$K.log)"; }
grep -h "eval @\|compiled \[\|compile FAILED" "$LOG/ac_seqflow_K$K.log" "$LOG/ac_dfseqflow_K$K.log"
ls "$OUT/AC_${SF}_K$K" "$OUT/AC_${DF}_K$K"

# 2. tables + figures (the mid-training checks; the final checks come from the 2080 Ti job)
$AC table "$OUT" > "$LOG/table.log" 2>&1 || { fail=1; echo "tables / figures FAILED (see $LOG/table.log)"; }
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
