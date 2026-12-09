#!/bin/bash
# Teleport collapse analysis, ONE A6000 job (the user, 2026-12-06: "fully decode what is happening ... then we can
# think of doing another training run"). No training: fmjepa/teleport_dynamics.py on saved checkpoints, one process per
# checkpoint (a Python fix made while the job runs applies to the checkpoints not yet done), then a retry pass for any
# checkpoint without a clean result, then figures/tables (fmjepa/teleport_dynamics_figs.py).
#   seq-flow, DF seq-flow  lambda 0.02 (job gear-fifth)  epochs 2, 4, 6, 8, 10  (snapshots _step26606.. + finals)
#   LeWM                   lambda 0.13 (gear-fifth/impel-down)  epochs 2, 4, 6, 8, 10
#   seq-flow, DF seq-flow  lambda 0.16 (job baratie)  epochs 2, 4, 6, 8, then 10 once baratie has written its finals
# Order: lambda-0.02 epoch 2 / 10 pairs first (the question), then the rest.
# VRAM holder (v2/tools/vram_hold.py, empty tensors, no compute) keeps the GPU above the A6000 10% memory floor.
# usage: bash experiments/v2/teleport/dynamics.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
LOG=v2/logs/$1
OUT=v2/analysis/teleport_dynamics
mkdir -p "$LOG" "$OUT" /dev/shm/stablewm/datasets
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
python -m py_compile fmjepa/teleport_dynamics.py fmjepa/teleport_dynamics_figs.py 2> "$LOG/py_compile.log" \
  && echo "scripts compile" || echo "py_compile FAILED (see $LOG/py_compile.log)"
cp "$STABLEWM_HOME/datasets/pointmaze_teleport_train.h5" /dev/shm/stablewm/datasets/
echo "staged teleport train to RAM in $(( $(date +%s) - t0 )) s"
export LOCAL_DATASET_DIR=/dev/shm/stablewm

clean() {  # 0 if the checkpoint has a result without errors
  local f="$OUT/$(echo "$1" | sed 's/^lewm://; s/@/_ep/').json"
  [ -f "$f" ] && python -c "import json,sys; sys.exit(1 if json.load(open(sys.argv[1]))['errors'] else 0)" "$f"
}
run() {
  for s in "$@"; do
    clean "$s" && continue
    python -u fmjepa/teleport_dynamics.py "$OUT" "$s" >> "$LOG/dynamics.log" 2>&1 \
      || echo "$s: errors or failure (see $LOG/dynamics.log)"
    echo "$s done ($(( ($(date +%s) - t0) / 60 )) min)"
  done
}
snaps() { for st in 26606 53212 79818 106424; do echo -n "$1_step$st "; done; }

L02="TF_seqflow_lam0.02_step26606 TF_seqflow_lam0.02 TF_dfseqflow_lam0.02_step26606 TF_dfseqflow_lam0.02"
L02="$L02 TF_seqflow_lam0.02_step53212 TF_seqflow_lam0.02_step79818 TF_seqflow_lam0.02_step106424"
L02="$L02 TF_dfseqflow_lam0.02_step53212 TF_dfseqflow_lam0.02_step79818 TF_dfseqflow_lam0.02_step106424"
LEWM="lewm:TF_lewm_lam0.13@2 lewm:TF_lewm_lam0.13@4 lewm:TF_lewm_lam0.13@6 lewm:TF_lewm_lam0.13@8 lewm:TF_lewm_lam0.13@10"
L16S="$(snaps TF_seqflow_lam0.16) $(snaps TF_dfseqflow_lam0.16)"
L16F="TF_seqflow_lam0.16 TF_dfseqflow_lam0.16"
echo "order: $L02 | $LEWM | $L16S | $L16F"
run $L02
run $LEWM
run $L16S
# lambda-0.16 finals: baratie writes them when its training ends (its probes.log appears after both are saved)
for i in $(seq 120); do
  [ -f v2/logs/baratie/probes.log ] && [ -f "$FMJEPA_CKPT/TF_seqflow_lam0.16.pt" ] && [ -f "$FMJEPA_CKPT/TF_dfseqflow_lam0.16.pt" ] && break
  [ "$i" = 1 ] && echo "waiting for the lambda-0.16 finals"
  sleep 60
done
run $L16F
echo "retry pass (checkpoints without a clean result)"
run $L02 $LEWM $L16S $L16F
fail=0
for s in $L02 $LEWM $L16S $L16F; do clean "$s" || { fail=1; echo "no clean result: $s"; }; done
python -u fmjepa/teleport_dynamics_figs.py > "$LOG/figs.log" 2>&1 || { fail=1; echo "figures failed (see $LOG/figs.log)"; }
cat "$LOG/figs.log"
kill $HOLD $MON 2>/dev/null
rm -f /dev/shm/stablewm/datasets/pointmaze_teleport_train.h5
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
