#!/bin/bash
# R1 (global collapse) at LeWM's scale (the user, 2026-12-08/09: "can we make a figure for it", "2080ti you can use 4
# 2080tis also", "submit r1 job"): seq-flow on LeWM's Push-T data at SIGReg weights 0.0001, 0.001, 0.01 and 0.11, one
# run per 2080 Ti, the Push-T screen's command and learning-rate schedule (2 epochs) stopped after 3,000 steps
# (--stop_after), float32 (FMJEPA_FP32=1: the 2080 Ti has no bf16) with activation checkpointing (no --no_grad_ckpt:
# fits 11 GB, same maths). No checkpoints are kept. Then the figure paper/figs/v2/r1_collapse.{pdf,png} and the table
# v2/paper_data/pusht_r1.{csv,md} (paper/figs/v2/make_r1_fig.py).
# Smoke check first: 20 steps at lambda 0.01 with torch.compile, retried without it if that fails (stop if both fail).
# usage: bash experiments/v2/r1_pusht.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
LOG=$REPO/v2/logs/$1
mkdir -p "$LOG"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
cleanup() { kill $MON 2>/dev/null; }
export FMJEPA_FP32=1 FMJEPA_RUNS=$REPO/v2/runs FMJEPA_WORKERS=3 OMP_NUM_THREADS=3
COMMON="--pred_indep --pred_direct --flow_depth 6 --df_tau_min 0.0 --tau_ctx 1.0 --mse_decay none --pred_mse 0.0 \
--pred_loss x --flow_head seq --enc_fm 1.0 --enc det --pred fm --bs 128 --lr 5e-05 --wd 0.001 --H 3 --K_enc 2 --K_pred 4 \
--data lewm_pusht --sched cos --seed 0 --sr_warmup 0 --flow_beta 0.5 --s0_frac 0.0 --act_lr_mult 1.0 --s_dist logn:-0.5 \
--epochs 2 --eval_every 1000000 --ckpt_every 0"
COMPILE=--compile

# 0. smoke check: 20 steps at lambda 0.01 on GPU 0 (with torch.compile, else without)
smoke() {
  rm -rf "$FMJEPA_RUNS/R1smoke_$1"
  CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR=/tmp/cc/s/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/s/inductor \
    python -u fmjepa/lewm_fm.py $COMMON $2 --name "R1smoke_$1" --lam 0.01 --stop_after 20 > "$LOG/smoke_$1.log" 2>&1 \
    && [ -f "$FMJEPA_RUNS/R1smoke_$1/result.json" ]
}
if smoke compile --compile; then
  echo "smoke check passed with torch.compile in $(( ($(date +%s) - t0) / 60 )) min"
elif smoke eager ""; then
  COMPILE=""
  echo "smoke check passed without torch.compile in $(( ($(date +%s) - t0) / 60 )) min (compiled smoke failed: $LOG/smoke_compile.log)"
else
  tail -30 "$LOG/smoke_compile.log" "$LOG/smoke_eager.log"
  echo "SMOKE CHECK FAILED"
  cleanup
  exit 1
fi
grep -h "max_mem_gb" "$FMJEPA_RUNS"/R1smoke_*/log.jsonl | tail -1
rm -rf "$FMJEPA_RUNS"/R1smoke_*

# 1. the four runs, one per GPU
fail=0
pids=()
lams=(0.0001 0.001 0.01 0.11)
for g in 0 1 2 3; do
  l=${lams[$g]}
  CUDA_VISIBLE_DEVICES=$g TRITON_CACHE_DIR=/tmp/cc/$g/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/$g/inductor \
    python -u fmjepa/lewm_fm.py $COMMON $COMPILE --name "R1_seqflow_lam$l" --lam "$l" --stop_after 3000 \
    > "$LOG/R1_seqflow_lam$l.log" 2>&1 &
  pids+=($!)
done
for g in 0 1 2 3; do
  l=${lams[$g]}
  if wait "${pids[$g]}"; then
    echo "lambda $l done ($(( ($(date +%s) - t0) / 60 )) min): $(grep FINAL "$LOG/R1_seqflow_lam$l.log" | cut -c1-200)"
  else
    fail=1
    echo "lambda $l FAILED (see $LOG/R1_seqflow_lam$l.log)"
  fi
done

# 2. figure and table
python -u paper/figs/v2/make_r1_fig.py 2>&1 | tee "$LOG/fig.log" || { fail=1; echo "figure FAILED"; }
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
