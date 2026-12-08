#!/bin/bash
# DF wall-correction pilot, round 1b (fmjepa/teleport_ft.py with FT_DISTILL=1): round 1 (job reverse-mountain) stopped
# at its gate (A: walls fixed but exit shares tilted toward (1,7), TV 0.20; B: wall push 3.06 vs the 3.0 bar). The user,
# 2026-12-08: "You decide what is optimal make sure your solution is general one that can be applied to any problem".
# Change: + self-distillation to the frozen WM0 on the replayed original windows (beta = 1), a general anchor for
# stochastic transitions; same collected data (round 1), same variants, steps, learning rate and gate rule.
# ONE A6000 job:
#   0. smoke check at tiny sizes (collect, both fine-tunes, gate, actor-critic on the fine-tuned model); stop on failure
#   1. (no collection: round 1's data, pointmaze_teleport_ar5_ftdf_{train,val}.h5)
#   2. fine-tune variant A (whole predictor) and B (first + last blocks + action encoder), 4,000 steps each
#   3. gate: wall push / exit prediction / drift / held-out / pi0-in-model for WM0, A, B; picks the winner or stops (3)
#   4. pi1: DF actor-critic from scratch in the winner, pi0's exact recipe (15,000 updates), checkpoints every 1,250,
#      no real-maze checks here (AC_MID_EVAL=0 AC_FINAL_EVAL=0): they run in a CPU job afterwards (ft_df_checks_cpu.sh)
# usage: bash experiments/v2/teleport/ft_df.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
OUT=v2/runs/teleport_ft2
export FT_DISTILL=1.0
mkdir -p "$LOG" "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
python -m py_compile fmjepa/teleport_env.py fmjepa/teleport_ft.py fmjepa/teleport_ft_run.py fmjepa/teleport_ac.py \
  fmjepa/teleport_ac_run.py fmjepa/teleport_drift.py 2> "$LOG/py_compile.log" \
  || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; cleanup; exit 1; }
unset LOCAL_DATASET_DIR  # read from $STABLEWM_HOME/datasets
export TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/ft/inductor TRITON_CACHE_DIR=/tmp/compile-cache/ft/triton
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4 FMJEPA_WORKERS=6
FT="python -u fmjepa/teleport_ft_run.py"
AC="python -u fmjepa/teleport_ac_run.py"
ACENV="AC_MID_EVAL=0 AC_FINAL_EVAL=0 AC_CKPT_EVERY=1250 AC_WORKERS=1 AC_SLOTS=1"
DS=$STABLEWM_HOME/datasets

# 0. smoke check
SM=v2/tmp/ft_smoke_$1
rm -rf "$SM"
mkdir -p "$SM"
cp v2/runs/teleport_ac/ksel.json "$SM/"
sm() { env SMOKE=1 "$@" >> "$LOG/smoke.log" 2>&1; }
if sm $FT collect "$SM" && sm $FT finetune "$SM" A && sm $FT finetune "$SM" B && sm $FT gate "$SM" \
   && sm env $ACENV AC_MAX_STEPS=50 $AC train "$(cat "$SM/winner.txt")" "$SM" \
   && ls "$SM"/AC_*_ftsmoke*/ac_40.pt > /dev/null 2>&1; then
  grep -h "collected\|trainable\|saved\|gate sets\|^\[WM0\]\|^\[A\]\|^\[B\]\|winner\|compiled \[\|compile FAILED" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min"
  grep -h "loss check" "$LOG/smoke.log"
  rm -rf "$SM" "$DS"/pointmaze_teleport_ar5_ftsmokedf_*.h5 "$FMJEPA_CKPT"/TA5_dfseqflow_lam0.16_ftsmoke*.pt
else
  grep -v "Warning\|warn(" "$LOG/smoke.log" | tail -50
  echo "SMOKE CHECK FAILED (see $LOG/smoke.log)"
  cleanup
  exit 1
fi

# 1-3. round 1's data, fine-tune A and B (with the anchor), gate
for f in pointmaze_teleport_ar5_ftdf_train.h5 pointmaze_teleport_ar5_ftdf_val.h5; do
  [ -f "$DS/$f" ] || { echo "missing $DS/$f (round 1 data)"; cleanup; exit 1; }
done
cp v2/runs/teleport_ft/collect.json "$OUT/"
for v in A B; do
  $FT finetune "$OUT" $v > "$LOG/finetune_$v.log" 2>&1 || { tail -30 "$LOG/finetune_$v.log"; echo "finetune $v FAILED"; cleanup; exit 1; }
  grep -h "trainable\|loss check\|\] it \|saved" "$LOG/finetune_$v.log"
done
$FT gate "$OUT" > "$LOG/gate.log" 2>&1
st=$?
grep -h "gate sets\|^\[WM0\]\|^\[A\]\|^\[B\]\|winner\|GATE" "$LOG/gate.log"
cat v2/paper_data/teleport/ft_gate_distill.md 2>/dev/null
if [ $st -ne 0 ]; then
  tail -20 "$LOG/gate.log"
  echo "stopped after the gate (exit $st): no actor-critic"
  cleanup
  exit $st
fi

# 4. pi1 in the winner
W=$(cat "$OUT/winner.txt")
cp v2/runs/teleport_ac/ksel.json "$OUT/"
env $ACENV $AC train "$W" "$OUT" > "$LOG/ac_$W.log" 2>&1
st=$?
grep -h "compiled \[\|compile FAILED\|upd 1 \|upd 4000 \|upd 8000 \|upd 12000 \|upd 14000 " "$LOG/ac_$W.log"
ls "$OUT/AC_$W"
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, exit $st (winner $W)"
exit $st
