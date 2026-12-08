#!/bin/bash
# Why the (1,7) bias? ONE A6000 job (the user, 2026-12-07: "Can we check why the 1,7 bias is happening" + "Check if
# the data is biased to a particular exit as well"). No training: fmjepa/teleport_bias.py
#   facts      the data: exit counts of every jump, of the training windows whose predicted step crosses a jump and of
#              windows with any jump; time spent after landing per exit; where near-zero actions occur; post-/pre-jump
#              action statistics per exit; exit vs teleport entrance
#   per ckpt   the prediction under 4 action settings for the last block (post-jump actions 0 / from other jumps /
#              true / whole block 0), same noise draws, and where the biased mean sits (centre of the latents, (1,7),
#              last frame)
#   table      v2/paper_data/teleport/bias_actions.{csv,md}, paper/figs/v2/teleport/bias_actions.{pdf,png}
# Also re-renders figures whose scripts were fixed after the last jobs (titles / epoch ticks): teleport_final_figs.py,
# teleport_dynamics_figs.py. One process per checkpoint; VRAM holder for the A6000 10% memory floor.
# usage: bash experiments/v2/teleport/bias.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
OUT=v2/analysis/teleport_bias
mkdir -p "$LOG" "$OUT" /dev/shm/stablewm/datasets
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
python -m py_compile fmjepa/teleport_bias.py fmjepa/teleport_dynamics_figs.py fmjepa/teleport_final_figs.py \
  2> "$LOG/py_compile.log" && echo "scripts compile" || echo "py_compile FAILED (see $LOG/py_compile.log)"
cp "$STABLEWM_HOME/datasets/pointmaze_teleport_train.h5" /dev/shm/stablewm/datasets/
echo "staged teleport train to RAM in $(( $(date +%s) - t0 )) s"
export LOCAL_DATASET_DIR=/dev/shm/stablewm
fail=0
python -u fmjepa/teleport_bias.py "$OUT" facts > "$LOG/facts.log" 2>&1 || { fail=1; echo "facts FAILED (see $LOG/facts.log)"; }
SPECS="TF_seqflow_lam0.02_step26606 TF_seqflow_lam0.02 TF_seqflow_lam0.16_step26606 TF_seqflow_lam0.16"
SPECS="$SPECS TF_dfseqflow_lam0.02_step26606 TF_dfseqflow_lam0.02 TF_dfseqflow_lam0.16_step26606 TF_dfseqflow_lam0.16"
SPECS="$SPECS lewm:TF_lewm_lam0.13@2 lewm:TF_lewm_lam0.13@10"
for s in $SPECS; do
  python -u fmjepa/teleport_bias.py "$OUT" "$s" >> "$LOG/bias.log" 2>&1 || { fail=1; echo "$s: errors or failure"; }
  echo "$s done ($(( ($(date +%s) - t0) / 60 )) min)"
done
python -u fmjepa/teleport_bias.py "$OUT" table > "$LOG/table.log" 2>&1 || { fail=1; echo "table FAILED (see $LOG/table.log)"; }
python -u fmjepa/teleport_final_figs.py > "$LOG/final_figs.log" 2>&1 || { fail=1; echo "final figs FAILED"; }
python -u fmjepa/teleport_dynamics_figs.py > "$LOG/dynamics_figs.log" 2>&1 || { fail=1; echo "dynamics figs FAILED"; }
kill $HOLD $MON 2>/dev/null
rm -f /dev/shm/stablewm/datasets/pointmaze_teleport_train.h5
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
