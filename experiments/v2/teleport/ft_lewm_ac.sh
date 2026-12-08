#!/bin/bash
# LeWM pi1: pi0's exact actor-critic recipe (15,000 updates, checkpoints every 1,250, same seeds; no real-maze checks
# here) in LeWM's corrected model, variant A (lewm:TA5_lewm_lam0.13_ftdA, fine-tuned in job cactus-island).
# DEVIATION from the pre-set gate rule: variant A missed the wall bar (wall push at step 20 = 3.17 against < 3.0; B 3.32),
# so the gate named no winner. The user decided on 2026-12-08: "Train LeWM anyway, then run checks for both". The real
# checks of seq-flow's and LeWM's pi1 follow in one CPU job (ft_checks_cpu.sh).
# ONE A6000 job. usage: bash experiments/v2/teleport/ft_lewm_ac.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
OLW=v2/runs/teleport_ft2_lw
SPEC=lewm:TA5_lewm_lam0.13_ftdA
RUN=AC_TA5_lewm_lam0.13_ftdA
mkdir -p "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
python -m py_compile fmjepa/teleport_ac.py fmjepa/teleport_ac_run.py 2> "$LOG/py_compile.log" \
  || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; cleanup; exit 1; }
[ -d "$STABLEWM_HOME/checkpoints/TA5_lewm_lam0.13_ftdA" ] || { echo "missing LeWM ftdA checkpoint"; cleanup; exit 1; }
[ -e "$OLW/$RUN" ] && { echo "$OLW/$RUN already exists: not overwriting"; cleanup; exit 1; }
unset LOCAL_DATASET_DIR
export TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/ft/inductor TRITON_CACHE_DIR=/tmp/compile-cache/ft/triton
export FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train OMP_NUM_THREADS=4 FMJEPA_WORKERS=4
export AC_MID_EVAL=0 AC_FINAL_EVAL=0 AC_CKPT_EVERY=1250 AC_WORKERS=1 AC_SLOTS=1
cp v2/runs/teleport_ac/ksel.json "$OLW/"
cat > "$OLW/deviation.txt" <<EOF
pi1 for LeWM trained in $SPEC although the gate named no winner (A wall push 3.17, B 3.32; bar < 3.0).
User decision 2026-12-08: "Train LeWM anyway, then run checks for both". Job $1.
EOF
python -u fmjepa/teleport_ac_run.py train "$SPEC" "$OLW" > "$LOG/ac_lewm.log" 2>&1
rc=$?
grep -h "compiled \[\|compile FAILED\|upd 2000 \|upd 14000 " "$LOG/ac_lewm.log"
[ $rc -eq 0 ] || tail -40 "$LOG/ac_lewm.log"
fail=$rc
for u in 3750 7500 11250 15000; do [ -f "$OLW/$RUN/ac_$u.pt" ] || { echo "missing $OLW/$RUN/ac_$u.pt"; fail=1; }; done
ls "$OLW" "$OLW/$RUN"
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
