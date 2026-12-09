#!/bin/bash
# Teleport finals on the decision-rate data (pointmaze_teleport_ar5_*: action repeat 5, one stored row per decision;
# job amazon-lily), ONE H100 job, all three runs side by side under MPS (the user's choice, 2026-12-07):
#   LeWM          (its own train.py, data=teleport_ar5: frameskip 1)  lambda 0.13  -> TA5_lewm_lam0.13
#   seq-flow      (FMJEPA_FS=1, FMJEPA_TELEPORT_DATA=..._ar5_train)   lambda 0.16  -> TA5_seqflow_lam0.16
#   DF seq-flow   (history noising, tau ~ U(0.9, 1))                  lambda 0.16  -> TA5_dfseqflow_lam0.16
# Flags = the TF_*_lam0.16 / TF_lewm_lam0.13 finals' except the data; 10 epochs each (~13,640 steps per epoch, ~136k
# steps, as before); seq-flow evaluates and snapshots every 27,280 steps (~2 epochs).
# Tail: in job gear-fifth the flow runs (~20 it/s) finished ~1.4 h before LeWM (~11.5 it/s), and LeWM alone sat under
# the H100's 75% util floor. Here each flow run is capped with CUDA_MPS_ACTIVE_THREAD_PERCENTAGE (FLOW_SM, default 50)
# so the three finish closer together, and LeWM gets more loader workers. VRAM holder (v2/tools/vram_hold.py, empty
# tensors) once all runs are past step 1000, for the 75% VRAM floor.
# In the same job:
#  * while training: the old-data checkpoints (TF_*) re-evaluated with the fixed energy score (es_over_mean_copy and
#    exit_share_tv added to fmjepa/probe_eval_teleport.py; the old data read from STABLEWM_HOME, not RAM)
#    -> v2/probes/teleport_final/ (the masked / marginal / unmasked numbers are recomputed with the same seeds)
#  * after training: probes + branching every 2 epochs for the TA5 models (true actions; nothing in a block follows the
#    jump) -> v2/probes/teleport_final_ar5/; figures and tables for both sets (TELE_SET=ar5 -> ar5_*; default final_*)
#   env FLOW_SM (50)  LEWM_WORKERS (24)  SF_WORKERS (8)
# usage: bash experiments/v2/teleport/train_ar5.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
LOG=v2/logs/$1
mkdir -p "$LOG" /dev/shm/stablewm/datasets
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
MARK=$LOG/.start_marker
touch "$MARK"
t0=$(date +%s)
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS started"; else echo "MPS unavailable: runs will time-slice"; fi
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -m py_compile fmjepa/lewm_fm.py fmjepa/lewm_data.py fmjepa/teleport_data.py fmjepa/probe_eval_teleport.py \
  fmjepa/teleport_final_figs.py 2> "$LOG/py_compile.log" && echo "scripts compile" || echo "py_compile FAILED"
for f in pointmaze_teleport_ar5_train.h5 pointmaze_teleport_ar5_val.h5; do
  cp "$STABLEWM_HOME/datasets/$f" /dev/shm/stablewm/datasets/
done
echo "staged ar5 train + val to RAM in $(( $(date +%s) - t0 )) s"
export LOCAL_DATASET_DIR=/dev/shm/stablewm
export FMJEPA_RUNS=$REPO/v2/runs/teleport
AR5ENV="FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train"

L_LEWM=0.13
L_FLOW=0.16
LEWM=TA5_lewm_lam$L_LEWM
SF=TA5_seqflow_lam$L_FLOW
DF=TA5_dfseqflow_lam$L_FLOW
BASE="--pred_indep --pred_direct --flow_depth 6 --df_tau_min 0.0 --tau_ctx 1.0 --mse_decay none --pred_mse 0.0 --pred_loss x --flow_head seq --enc_fm 1.0 --enc det --pred fm --bs 128 --lr 5e-05 --wd 0.001 --H 3 --K_enc 2 --K_pred 4 --sched cos --seed 0 --sr_warmup 0 --flow_beta 0.5 --s0_frac 0.0 --act_lr_mult 1.0 --s_dist logn:-0.5 --no_grad_ckpt --compile --data lewm_teleport"
FULL="--epochs 10 --eval_every 27280 --val_every 1000 --ckpt_every 5000 --snap_every 27280 --save"

( cd external/le-wm && TRITON_CACHE_DIR=/tmp/compile-cache/lewm/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/lewm/inductor \
  python -u train.py data=teleport_ar5 img_size=112 loss.sigreg.weight=$L_LEWM trainer.max_epochs=10 \
  num_workers=${LEWM_WORKERS:-24} output_model_name=$LEWM subdir=$LEWM hydra.run.dir=$REPO/v2/runs/teleport/$LEWM/hydra \
  +trainer.default_root_dir=$REPO/v2/runs/teleport/$LEWM ++wandb.enabled=false ) > "$LOG/lewm.log" 2>&1 &
P0=$!
env $AR5ENV CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${FLOW_SM:-50} FMJEPA_WORKERS=${SF_WORKERS:-8} \
  TRITON_CACHE_DIR=/tmp/compile-cache/sf/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/sf/inductor \
  python -u fmjepa/lewm_fm.py $BASE --name $SF --lam $L_FLOW $FULL > "$LOG/seqflow.log" 2>&1 &
P1=$!
env $AR5ENV CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${FLOW_SM:-50} FMJEPA_WORKERS=${SF_WORKERS:-8} \
  TRITON_CACHE_DIR=/tmp/compile-cache/df/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/df/inductor \
  python -u fmjepa/lewm_fm.py ${BASE/--df_tau_min 0.0/--df --df_tau_min 0.9} --name $DF --lam $L_FLOW $FULL \
  > "$LOG/dfseqflow.log" 2>&1 &
P2=$!
echo "started: LeWM pid $P0, seq-flow pid $P1, DF seq-flow pid $P2 (flow SM cap ${FLOW_SM:-50}%)"

# once all three are warm: the VRAM holder, then the old-data re-evaluation (fixed energy score) in the background
( for i in $(seq 120); do
    grep -q "^it 1000 " "$LOG/seqflow.log" 2>/dev/null && grep -q "^it 1000 " "$LOG/dfseqflow.log" 2>/dev/null \
      && grep -q "step [0-9]*000/" "$LOG/lewm.log" 2>/dev/null && break
    sleep 15
  done
  echo "all runs warm after $(( ($(date +%s) - t0) / 60 )) min"
  python -u v2/tools/vram_hold.py 0.80 14 14 0 > "$LOG/vram_hold.log" 2>&1 &
  echo $! > "$LOG/.hold_pid"
  OLD=""
  for r in TF_seqflow_lam0.02 TF_seqflow_lam0.16 TF_dfseqflow_lam0.02 TF_dfseqflow_lam0.16; do
    for st in 26606 53212 79818 106424; do OLD="$OLD ${r}_step$st"; done
    OLD="$OLD $r"
  done
  for e in 2 4 6 8 10; do OLD="$OLD lewm:TF_lewm_lam0.13@$e"; done
  env -u LOCAL_DATASET_DIR FMJEPA_FS=5 FMJEPA_TELEPORT_DATA=pointmaze_teleport_train \
    python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_final $OLD || echo "old-data re-evaluation FAILED"
) > "$LOG/pre.log" 2>&1 &
PRE=$!

fail=0
wait $P0 || { fail=1; echo "LeWM FAILED (see $LOG/lewm.log)"; }
echo "LeWM finished $(date) ($(( ($(date +%s) - t0) / 60 )) min)"
wait $P1 || { fail=1; echo "seq-flow FAILED (see $LOG/seqflow.log)"; }
echo "seq-flow finished $(date) ($(( ($(date +%s) - t0) / 60 )) min)"
wait $P2 || { fail=1; echo "DF seq-flow FAILED (see $LOG/dfseqflow.log)"; }
echo "DF seq-flow finished $(date) ($(( ($(date +%s) - t0) / 60 )) min)"
wait $PRE
grep "score" "$LOG/pre.log" | grep -v "Warning\|warn(" > "$LOG/old_probe_table.txt"
grep -q "FAILED" "$LOG/pre.log" && echo "the old-data re-evaluation reported a failure (see $LOG/pre.log)"

src=$(find "$HOME/.cache/stable-pretraining/runs" -name metrics.csv -newer "$MARK" 2>/dev/null | head -1)
if [ -n "$src" ]; then
  dst=v2/runs/teleport/$LEWM/csv_logs/version_0
  mkdir -p "$dst" && cp "$src" "$dst/metrics.csv" && dirname "$src" > "$dst/SOURCE_stable_pretraining_run_dir.txt"
  echo "LeWM metrics.csv copied from $(dirname "$src")"
else
  echo "LeWM metrics.csv not found"
fi

specs=""
for e in 2 4 6 8 10; do
  [ -f "$STABLEWM_HOME/checkpoints/$LEWM/weights_epoch_$e.pt" ] && specs="$specs lewm:$LEWM@$e"
done
for r in $SF $DF; do
  specs="$specs $(cd "$FMJEPA_CKPT" && ls ${r}_step*.pt 2>/dev/null | sed 's/\.pt$//' | sort -V | tr '\n' ' ')"
  [ -f "$FMJEPA_CKPT/$r.pt" ] && specs="$specs $r"
done
echo "evaluating:$specs"
env $AR5ENV python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_final_ar5 $specs > "$LOG/probes.log" 2>&1 \
  || { fail=1; echo "ar5 probe evaluation failed (see $LOG/probes.log)"; }
grep "score" "$LOG/probes.log" | grep -v "Warning\|warn(" | tee "$LOG/probe_table.txt"
TELE_SET=ar5 python -u fmjepa/teleport_final_figs.py > "$LOG/figs_ar5.log" 2>&1 || { fail=1; echo "ar5 figures failed"; }
python -u fmjepa/teleport_final_figs.py > "$LOG/figs_old.log" 2>&1 || { fail=1; echo "old-data figures failed"; }
grep -v "Warning\|warn(" "$LOG/figs_ar5.log" | tail -8
[ -f "$LOG/.hold_pid" ] && kill "$(cat "$LOG/.hold_pid")" 2>/dev/null
echo quit | nvidia-cuda-mps-control 2>/dev/null
kill $MON 2>/dev/null
rm -f /dev/shm/stablewm/datasets/pointmaze_teleport_ar5_*.h5
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
