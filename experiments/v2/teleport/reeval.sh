#!/bin/bash
# Teleport branching re-evaluation, ONE A6000 job (the user, 2026-12-07: "Yes run reeval"). No training.
# Job jaya showed that the branching evaluation's "masked" input (the 2 post-jump actions of the conditioning block set
# to 0) reads as a (1,7) landing. fmjepa/probe_eval_teleport.py now also reports "marginal" (those actions taken from
# other jump windows, a different donor per sample = future actions unknown), the new primary; masked and unmasked are
# recomputed with the same seeds (identical to before). Re-run for every saved checkpoint:
#   VAL jump windows    LeWM lambda 0.13 epochs 2-10; seq-flow and DF at lambda 0.02 and 0.16, epochs 2-10
#                       -> v2/probes/teleport_final/ (overwrites; the masked numbers are unchanged)
#   TRAIN jump windows  the train-window diagnostic set (LeWM ep 10; flow models ep 2 + 10, both lambdas)
#                       -> v2/probes/teleport_trainwin/
# then all teleport figures/tables (teleport_final_figs.py, MODE = marginal) and the bias figure (labels fixed).
# usage: bash experiments/v2/teleport/reeval.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=v2/logs/$1
mkdir -p "$LOG" /dev/shm/stablewm/datasets
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
python -m py_compile fmjepa/probe_eval_teleport.py fmjepa/teleport_final_figs.py fmjepa/teleport_bias.py \
  2> "$LOG/py_compile.log" && echo "scripts compile" || echo "py_compile FAILED (see $LOG/py_compile.log)"
for f in pointmaze_teleport_train.h5 pointmaze_teleport_val.h5; do
  cp "$STABLEWM_HOME/datasets/$f" /dev/shm/stablewm/datasets/
done
echo "staged teleport train + val to RAM in $(( $(date +%s) - t0 )) s"
export LOCAL_DATASET_DIR=/dev/shm/stablewm
fail=0
VAL=""
for r in TF_seqflow_lam0.02 TF_seqflow_lam0.16 TF_dfseqflow_lam0.02 TF_dfseqflow_lam0.16; do
  for st in 26606 53212 79818 106424; do VAL="$VAL ${r}_step$st"; done
  VAL="$VAL $r"
done
LEWM="lewm:TF_lewm_lam0.13@2 lewm:TF_lewm_lam0.13@4 lewm:TF_lewm_lam0.13@6 lewm:TF_lewm_lam0.13@8 lewm:TF_lewm_lam0.13@10"
echo "VAL:$VAL $LEWM"
python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_final $VAL $LEWM > "$LOG/probes.log" 2>&1 \
  || { fail=1; echo "VAL evaluation failed (see $LOG/probes.log)"; }
grep "score" "$LOG/probes.log" | grep -v "Warning\|warn(" | tee "$LOG/probe_table.txt"
echo "VAL done ($(( ($(date +%s) - t0) / 60 )) min)"
TW="lewm:TF_lewm_lam0.13@10"
for r in TF_seqflow_lam0.02 TF_seqflow_lam0.16 TF_dfseqflow_lam0.02 TF_dfseqflow_lam0.16; do TW="$TW ${r}_step26606 $r"; done
WINDOWS=train python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_trainwin $TW > "$LOG/trainwin.log" 2>&1 \
  || { fail=1; echo "train-window evaluation failed (see $LOG/trainwin.log)"; }
grep "score" "$LOG/trainwin.log" | grep -v "Warning\|warn(" | tee "$LOG/trainwin_table.txt"
python -u fmjepa/teleport_final_figs.py > "$LOG/figs.log" 2>&1 || { fail=1; echo "figures failed (see $LOG/figs.log)"; }
cat "$LOG/figs.log"
python -u fmjepa/teleport_bias.py v2/analysis/teleport_bias table > "$LOG/bias_table.log" 2>&1 \
  || { fail=1; echo "bias figure failed (see $LOG/bias_table.log)"; }
kill $HOLD $MON 2>/dev/null
rm -f /dev/shm/stablewm/datasets/pointmaze_teleport_*.h5
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
