#!/bin/bash
# Teleport final seq-flow + DF seq-flow at lambda 0.16, ONE A6000 job (the user's choice, 2026-12-06), two runs side by
# side under MPS. Why: the lambda-0.02 finals (job gear-fifth) branch well at epoch 2 but collapse onto the sealed (1,7)
# exit by epoch 10, and the user judged 0.02 too low. 0.16 = the v1 paper's teleport lambda (0.037) scaled by the same
# factor as Push-T (v1 0.025 -> 0.11, x4.4) -- the user's call. LeWM is not retrained (TF_lewm_lam0.13, done).
#   seq-flow                                          lambda 0.16  -> TF_seqflow_lam0.16
#   DF seq-flow   (history noising, tau ~ U(0.9, 1))  lambda 0.16  -> TF_dfseqflow_lam0.16
# Flags = the lambda-0.02 finals' (experiments/v2/teleport/final.sh) except --lam. Same job, also:
#  * at the start, while training runs: the train-window diagnostic (fmjepa/probe_eval_teleport.py WINDOWS=train) for
#    the lambda-0.02 models (epoch 2 snapshot, final) and LeWM epoch 10 -> v2/probes/teleport_trainwin/, then the
#    figures (fmjepa/teleport_final_figs.py; also re-renders the lambda-0.02 set with the grid fix). Doubles as an
#    early check of both edited scripts, so a bug shows up hours before the end (python files are read when started).
#  * after training: probes + branching every 2 epochs for the lambda-0.16 models (snapshots + finals) ->
#    v2/probes/teleport_final/, the train-window diagnostic for their epoch-2 snapshot and final, and all figures.
#   env SF_WORKERS (6)  loader workers per run (no effect on the data order)
# usage: bash experiments/v2/teleport/final_lam016.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
LOG=v2/logs/$1
mkdir -p "$LOG" /dev/shm/stablewm/datasets
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS started"; else echo "MPS unavailable: runs will time-slice"; fi
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -m py_compile fmjepa/probe_eval_teleport.py fmjepa/teleport_final_figs.py 2> "$LOG/py_compile.log" \
  && echo "edited scripts compile" || echo "py_compile FAILED (see $LOG/py_compile.log); training continues"
for f in pointmaze_teleport_train.h5 pointmaze_teleport_val.h5; do  # val too: the evaluation reads it from the same folder
  cp "$STABLEWM_HOME/datasets/$f" /dev/shm/stablewm/datasets/
done
echo "staged teleport train + val to RAM in $(( $(date +%s) - t0 )) s"
export LOCAL_DATASET_DIR=/dev/shm/stablewm
export FMJEPA_RUNS=$REPO/v2/runs/teleport

L_FLOW=0.16
SF=TF_seqflow_lam$L_FLOW
DF=TF_dfseqflow_lam$L_FLOW
OLD="TF_seqflow_lam0.02 TF_dfseqflow_lam0.02"
BASE="--pred_indep --pred_direct --flow_depth 6 --df_tau_min 0.0 --tau_ctx 1.0 --mse_decay none --pred_mse 0.0 --pred_loss x --flow_head seq --enc_fm 1.0 --enc det --pred fm --bs 128 --lr 5e-05 --wd 0.001 --H 3 --K_enc 2 --K_pred 4 --sched cos --seed 0 --sr_warmup 0 --flow_beta 0.5 --s0_frac 0.0 --act_lr_mult 1.0 --s_dist logn:-0.5 --no_grad_ckpt --compile --data lewm_teleport"
FULL="--epochs 10 --eval_every 26606 --val_every 1000 --ckpt_every 5000 --snap_every 26606 --save"

FMJEPA_WORKERS=${SF_WORKERS:-6} TRITON_CACHE_DIR=/tmp/compile-cache/sf/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/sf/inductor \
  python -u fmjepa/lewm_fm.py $BASE --name $SF --lam $L_FLOW $FULL > "$LOG/seqflow.log" 2>&1 &
P1=$!
FMJEPA_WORKERS=${SF_WORKERS:-6} TRITON_CACHE_DIR=/tmp/compile-cache/df/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/df/inductor \
  python -u fmjepa/lewm_fm.py ${BASE/--df_tau_min 0.0/--df --df_tau_min 0.9} --name $DF --lam $L_FLOW $FULL \
  > "$LOG/dfseqflow.log" 2>&1 &
P2=$!
echo "started: seq-flow pid $P1, DF seq-flow pid $P2"

# train-window diagnostic for the lambda-0.02 models + figures, while training runs (after both runs have compiled)
( for i in $(seq 90); do
    grep -q "^it 1000 " "$LOG/seqflow.log" 2>/dev/null && grep -q "^it 1000 " "$LOG/dfseqflow.log" 2>/dev/null && break
    sleep 10
  done
  pre=""
  for r in $OLD; do pre="$pre ${r}_step26606 $r"; done
  echo "train-window diagnostic:$pre lewm:TF_lewm_lam0.13@10"
  WINDOWS=train python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_trainwin lewm:TF_lewm_lam0.13@10 $pre \
    || echo "train-window diagnostic (lambda 0.02) FAILED"
  python -u fmjepa/teleport_final_figs.py || echo "figures (pre) FAILED"
) > "$LOG/pre.log" 2>&1 &
PRE=$!

fail=0
wait $P1 || { fail=1; echo "seq-flow FAILED (see $LOG/seqflow.log)"; }
echo "seq-flow finished $(date)"
wait $P2 || { fail=1; echo "DF seq-flow FAILED (see $LOG/dfseqflow.log)"; }
echo "DF seq-flow finished $(date)"
wait $PRE
grep -q "FAILED" "$LOG/pre.log" && echo "the start-of-job diagnostic/figures reported a failure (see $LOG/pre.log)"

# probes + branching every 2 epochs for the lambda-0.16 models (train and val files read from RAM)
specs=""
for r in $SF $DF; do
  specs="$specs $(cd "$FMJEPA_CKPT" && ls ${r}_step*.pt 2>/dev/null | sed 's/\.pt$//' | sort -V | tr '\n' ' ')"
  [ -f "$FMJEPA_CKPT/$r.pt" ] && specs="$specs $r"
done
echo "evaluating:$specs"
python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_final $specs > "$LOG/probes.log" 2>&1 \
  || { fail=1; echo "probe evaluation failed (see $LOG/probes.log)"; }
grep "score" "$LOG/probes.log" | grep -v "Warning\|warn(" | tee "$LOG/probe_table.txt"
tw=""
for r in $SF $DF; do
  [ -f "$FMJEPA_CKPT/${r}_step26606.pt" ] && tw="$tw ${r}_step26606"
  [ -f "$FMJEPA_CKPT/$r.pt" ] && tw="$tw $r"
done
echo "train-window diagnostic:$tw"
WINDOWS=train python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_trainwin $tw > "$LOG/trainwin.log" 2>&1 \
  || { fail=1; echo "train-window diagnostic failed (see $LOG/trainwin.log)"; }
grep "score" "$LOG/pre.log" "$LOG/trainwin.log" | grep -v "Warning\|warn(" | tee "$LOG/trainwin_table.txt"
python -u fmjepa/teleport_final_figs.py > "$LOG/figs.log" 2>&1 || { fail=1; echo "figures failed (see $LOG/figs.log)"; }
cat "$LOG/figs.log"
echo quit | nvidia-cuda-mps-control 2>/dev/null
kill $MON 2>/dev/null
rm -f /dev/shm/stablewm/datasets/pointmaze_teleport_*.h5
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
