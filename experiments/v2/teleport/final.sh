#!/bin/bash
# Teleport final models, ONE GPU job (H100 job gear-fifth; earlier attempts: enies-lobby on an A6000, egghead on an H100
# with too few LeWM loader workers, both cancelled early), after the 2-epoch lambda screen (job zou; lambdas confirmed by the user):
#   LeWM          (its own train.py, commit 8edfeb3)  lambda 0.13  -> TF_lewm_lam0.13
#   seq-flow                                          lambda 0.02  -> TF_seqflow_lam0.02
#   DF seq-flow   (history noising, tau ~ U(0.9, 1))  lambda 0.02  -> TF_dfseqflow_lam0.02
# 10 epochs each (13,303 steps per epoch), all three side by side on the one GPU under MPS. Then, in the same job:
# RBF position probes + branching metrics (fmjepa/probe_eval_teleport.py) every 2 epochs for all three models
# (LeWM's per-epoch weights, seq-flow's --snap_every snapshots, the final checkpoints) and the paper figures/tables
# (fmjepa/teleport_final_figs.py -> paper/figs/v2/teleport/final_*, v2/paper_data/teleport/final_*).
# Flags are the screen's (experiments/v2/teleport/screen.cmds) except: 10 epochs, more loader workers (the screen used
# 1 per LeWM run to fit 8 runs on 15 CPUs; worker counts do not change the data order), seq-flow evaluates in training
# every 2 epochs.
#   env LEWM_WORKERS (6)  SF_WORKERS (4)  loader workers per LeWM / seq-flow run
#   env VRAM_HOLD=1       hold idle GPU memory with empty tensors (v2/tools/vram_hold.py) to stay above the H100 VRAM
#                         floor (75%); approved by the user for this job
# usage: bash experiments/v2/teleport/final.sh LOGNAME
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
HOLD=""
if [ "${VRAM_HOLD:-0}" = 1 ]; then
  python -u v2/tools/vram_hold.py > "$LOG/vram_hold.log" 2>&1 &
  HOLD=$!
  echo "VRAM holder pid $HOLD"
fi
for f in pointmaze_teleport_train.h5 pointmaze_teleport_val.h5; do  # val too: the evaluation reads it from the same folder
  cp "$STABLEWM_HOME/datasets/$f" /dev/shm/stablewm/datasets/
done
echo "staged teleport train + val to RAM in $(( $(date +%s) - t0 )) s"
export LOCAL_DATASET_DIR=/dev/shm/stablewm
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!

L_LEWM=0.13
L_FLOW=0.02
LEWM=TF_lewm_lam$L_LEWM
SF=TF_seqflow_lam$L_FLOW
DF=TF_dfseqflow_lam$L_FLOW
BASE="--pred_indep --pred_direct --flow_depth 6 --df_tau_min 0.0 --tau_ctx 1.0 --mse_decay none --pred_mse 0.0 --pred_loss x --flow_head seq --enc_fm 1.0 --enc det --pred fm --bs 128 --lr 5e-05 --wd 0.001 --H 3 --K_enc 2 --K_pred 4 --sched cos --seed 0 --sr_warmup 0 --flow_beta 0.5 --s0_frac 0.0 --act_lr_mult 1.0 --s_dist logn:-0.5 --no_grad_ckpt --compile --data lewm_teleport"
FULL="--epochs 10 --eval_every 26606 --val_every 1000 --ckpt_every 5000 --snap_every 26606 --save"

( cd external/le-wm && TRITON_CACHE_DIR=/tmp/compile-cache/lewm/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/lewm/inductor \
  python -u train.py data=teleport img_size=112 loss.sigreg.weight=$L_LEWM trainer.max_epochs=10 num_workers=${LEWM_WORKERS:-6} \
  output_model_name=$LEWM subdir=$LEWM hydra.run.dir=$REPO/v2/runs/teleport/$LEWM/hydra \
  +trainer.default_root_dir=$REPO/v2/runs/teleport/$LEWM ++wandb.enabled=false ) > "$LOG/lewm.log" 2>&1 &
P0=$!
FMJEPA_WORKERS=${SF_WORKERS:-4} TRITON_CACHE_DIR=/tmp/compile-cache/sf/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/sf/inductor \
  python -u fmjepa/lewm_fm.py $BASE --name $SF --lam $L_FLOW $FULL > "$LOG/seqflow.log" 2>&1 &
P1=$!
FMJEPA_WORKERS=${SF_WORKERS:-4} TRITON_CACHE_DIR=/tmp/compile-cache/df/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/df/inductor \
  python -u fmjepa/lewm_fm.py ${BASE/--df_tau_min 0.0/--df --df_tau_min 0.9} --name $DF --lam $L_FLOW $FULL \
  > "$LOG/dfseqflow.log" 2>&1 &
P2=$!
echo "started: LeWM pid $P0, seq-flow pid $P1, DF seq-flow pid $P2"
fail=0
wait $P0 || { fail=1; echo "LeWM FAILED (see $LOG/lewm.log)"; }
echo "LeWM finished $(date)"
wait $P1 || { fail=1; echo "seq-flow FAILED (see $LOG/seqflow.log)"; }
echo "seq-flow finished $(date)"
wait $P2 || { fail=1; echo "DF seq-flow FAILED (see $LOG/dfseqflow.log)"; }
echo "DF seq-flow finished $(date)"

# LeWM's loss curves: stable-pretraining's Manager writes metrics.csv into its own run folder under
# $HOME/.cache/stable-pretraining/runs/; this job starts exactly one LeWM run, so take the one created after the marker
src=$(find "$HOME/.cache/stable-pretraining/runs" -name metrics.csv -newer "$MARK" 2>/dev/null | head -1)
if [ -n "$src" ]; then
  dst=v2/runs/teleport/$LEWM/csv_logs/version_0
  mkdir -p "$dst" && cp "$src" "$dst/metrics.csv" && dirname "$src" > "$dst/SOURCE_stable_pretraining_run_dir.txt"
  echo "LeWM metrics.csv copied from $(dirname "$src")"
else
  echo "LeWM metrics.csv not found"
fi

# probes + branching every 2 epochs (train and val files read from RAM)
specs=""
for e in 2 4 6 8 10; do
  [ -f "$STABLEWM_HOME/checkpoints/$LEWM/weights_epoch_$e.pt" ] && specs="$specs lewm:$LEWM@$e"
done
for r in $SF $DF; do
  specs="$specs $(cd "$FMJEPA_CKPT" && ls ${r}_step*.pt 2>/dev/null | sed 's/\.pt$//' | sort -V | tr '\n' ' ')"
  [ -f "$FMJEPA_CKPT/$r.pt" ] && specs="$specs $r"
done
echo "evaluating:$specs"
python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_final $specs > "$LOG/probes.log" 2>&1 \
  || { fail=1; echo "probe evaluation failed (see $LOG/probes.log)"; }
grep "score" "$LOG/probes.log" | grep -v "Warning\|warn(" | tee "$LOG/probe_table.txt"
python v2/tools/validate_palette.py "#2A78D6,#EB6834,#1BAF7A" --mode light > "$LOG/palette_check.txt" 2>&1 \
  || echo "palette check reported a FAIL (see $LOG/palette_check.txt)"
python -u fmjepa/teleport_final_figs.py > "$LOG/figs.log" 2>&1 || { fail=1; echo "figures failed (see $LOG/figs.log)"; }
cat "$LOG/figs.log"
[ -n "$HOLD" ] && kill $HOLD 2>/dev/null
echo quit | nvidia-cuda-mps-control 2>/dev/null
kill $MON 2>/dev/null
rm -f /dev/shm/stablewm/datasets/pointmaze_teleport_*.h5
echo "done, fail=$fail"
exit $fail
