#!/bin/bash
# The real-data correction round (fmjepa/teleport_ft.py, round 1b settings: self-distillation anchor beta = 1, variants A
# and B, the same gate rule) for seq-flow (K = 2) and LeWM, as done for DF in jobs reverse-mountain / whiskey-peak (the
# user, 2026-12-08: "If this works submit 1 job with both seq flow and lewm aswell on 1 a6000"). LeWM is fine-tuned with
# its own model class and its own training loss (le-wm lejepa_forward); its encoder is frozen like the flows'.
# ONE A6000 job:
#   0. smoke check at tiny sizes for both arms (collect, both fine-tunes, gate, actor-critic); stop on failure
#   1. collect seq-flow's episodes (50 pi0 + 100 exploration), then seq-flow's two fine-tunes on the GPU while LeWM's
#      episodes are collected on the CPU, then LeWM's fine-tunes while seq-flow's gate runs, then LeWM's gate
#   2. pi1 for each arm whose gate passed, both trained at once (pi0's recipe, 15,000 updates, checkpoints every 1,250,
#      no real-maze checks here: CPU job ft_checks_cpu.sh afterwards)
# usage: bash experiments/v2/teleport/ft_both.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
OSF=v2/runs/teleport_ft2_sf
OLW=v2/runs/teleport_ft2_lw
mkdir -p "$LOG" "$OSF" "$OLW"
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
unset LOCAL_DATASET_DIR
export TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/ft/inductor TRITON_CACHE_DIR=/tmp/compile-cache/ft/triton
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4 FMJEPA_WORKERS=4
export FT_DISTILL=1.0 FT_WORKERS=10
FT="python -u fmjepa/teleport_ft_run.py"
AC="python -u fmjepa/teleport_ac_run.py"
ACENV="AC_MID_EVAL=0 AC_FINAL_EVAL=0 AC_CKPT_EVERY=1250 AC_WORKERS=1 AC_SLOTS=1"
DS=$STABLEWM_HOME/datasets

# 0. smoke check, both arms
for arm in seqflow lewm; do
  SM=v2/tmp/ftboth_smoke_${arm}_$1
  rm -rf "$SM"
  mkdir -p "$SM"
  cp v2/runs/teleport_ac/ksel.json "$SM/"
  sm() { env SMOKE=1 FT_ARM=$arm "$@" >> "$LOG/smoke_$arm.log" 2>&1; }
  if sm $FT collect "$SM" && sm $FT finetune "$SM" A && sm $FT finetune "$SM" B && sm $FT gate "$SM" \
     && sm env $ACENV AC_MAX_STEPS=50 $AC train "$(cat "$SM/winner.txt")" "$SM" \
     && ls "$SM"/AC_*_ftsmoke*/ac_40.pt > /dev/null 2>&1; then
    grep -h "collected\|trainable\|loss check\|saved\|^\[WM0\]\|^\[A\]\|^\[B\]\|winner\|compile FAILED" "$LOG/smoke_$arm.log"
    echo "smoke check $arm passed ($(( ($(date +%s) - t0) / 60 )) min)"
    rm -rf "$SM"
  else
    grep -v "Warning\|warn(" "$LOG/smoke_$arm.log" | tail -50
    echo "SMOKE CHECK FAILED for $arm (see $LOG/smoke_$arm.log)"
    cleanup
    exit 1
  fi
done
rm -rf "$DS"/pointmaze_teleport_ar5_ftsmoke*.h5 "$FMJEPA_CKPT"/TA5_*_ftsmoke*.pt "$STABLEWM_HOME"/checkpoints/TA5_lewm_lam0.13_ftsmoke*

# 1. collect / fine-tune / gate, overlapped so the GPU keeps working while episodes render on the CPU
ft_two() {  # $1 arm, $2 out
  for v in A B; do
    FT_ARM=$1 $FT finetune "$2" $v > "$LOG/finetune_$1_$v.log" 2>&1 || { echo "finetune $1 $v FAILED"; return 1; }
  done
}
FT_ARM=seqflow $FT collect "$OSF" > "$LOG/collect_seqflow.log" 2>&1 || { tail -30 "$LOG/collect_seqflow.log"; echo "collect seqflow FAILED"; cleanup; exit 1; }
ft_two seqflow "$OSF" &
P1=$!
FT_ARM=lewm $FT collect "$OLW" > "$LOG/collect_lewm.log" 2>&1 || { tail -30 "$LOG/collect_lewm.log"; echo "collect lewm FAILED"; cleanup; exit 1; }
wait $P1 || { cleanup; exit 1; }
ft_two lewm "$OLW" &
P2=$!
FT_ARM=seqflow $FT gate "$OSF" > "$LOG/gate_seqflow.log" 2>&1
GS=$?
wait $P2 || { cleanup; exit 1; }
FT_ARM=lewm $FT gate "$OLW" > "$LOG/gate_lewm.log" 2>&1
GL=$?
grep -h "collected" "$LOG"/collect_*.log
grep -h "trainable\|loss check\|\] it 3999\|saved" "$LOG"/finetune_*.log
for a in seqflow lewm; do grep -h "^\[WM0\]\|^\[A\]\|^\[B\]\|winner\|GATE" "$LOG/gate_$a.log"; done
cat v2/paper_data/teleport/ft_gate_distill_sf.md v2/paper_data/teleport/ft_gate_distill_lw.md 2>/dev/null

# 2. pi1 for each arm that passed, trained together
pids=""
for pair in "$GS:$OSF:seqflow" "$GL:$OLW:lewm"; do
  IFS=: read -r g o a <<< "$pair"
  if [ "$g" -eq 0 ] && [ -f "$o/winner.txt" ]; then
    cp v2/runs/teleport_ac/ksel.json "$o/"
    W=$(cat "$o/winner.txt")
    env $ACENV $AC train "$W" "$o" > "$LOG/ac_$a.log" 2>&1 &
    pids="$pids $!"
    echo "$a: training pi1 in $W"
  else
    echo "$a: gate did not pass (exit $g): no actor-critic"
  fi
done
fail=0
for p in $pids; do wait $p || fail=1; done
grep -h "compiled \[\|compile FAILED\|upd 14000 " "$LOG"/ac_*.log 2>/dev/null
ls "$OSF" "$OLW"
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail, gates seqflow=$GS lewm=$GL"
exit $fail
