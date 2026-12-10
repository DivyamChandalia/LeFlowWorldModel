#!/bin/bash
# Causal test of the R2 mechanism (docs/lambda_theory.md Section 7; review 2026-12-10: "manipulate SIGReg gradient noise
# independently of lambda"). Run because L_seqflow_lam2 (job lodestar) shows R2 at 35k steps. ONE GPU job, two seq-flow
# runs side by side under MPS, the 10-epoch finals' command and schedule, stopped after 35,000 steps (--stop_after), so
# both compare step for step with L_seqflow_lam2's evaluations at 2k / 8k / 20k and its 35k evaluation:
#   L_seqflow_lam2_proj8192: lambda 2 with 8,192 SIGReg projections instead of 1,024. Same expected objective; the
#     projection part of the SIGReg gradient noise (~70% of its variance, job momoiro) shrinks 8x, so the noise is
#     ~0.62x, the noise of lambda ~1.25 at 1,024 projections.
#   L_seqflow_lam1.25: lambda 1.25 with 1,024 projections (the noise-equivalent weight).
# If gradient noise causes R2, lam2_proj8192 behaves like lam1.25 and better than lam2; if not, like lam2.
# GPU: an H100 (Push-T staged in /dev/shm, holder target 80%: the 75% floor) or an A6000 (data read from beegfs, holder
# target 25%: the 10% floor), chosen from the GPU's memory. The holder runs from the start; each run reserves 14 GiB in
# its caching allocator at startup (FMJEPA_PREALLOC_GB) and the runs start 45 s apart, so the holder releases memory
# before each run compiles.
# Outputs: v2/runs/L_seqflow_lam{2_proj8192,1.25}/, paper/figs/v2/r2_noise.{pdf,png}, v2/paper_data/pusht_r2_noise.{csv,md}.
# usage: bash experiments/v2/r2_noise.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
LOG=$REPO/v2/logs/$1
mkdir -p "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
el() { echo "$(( ($(date +%s) - t0) / 60 )) min"; }
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader
    free -g | awk '/Mem/ {print "ram_used_gb", $3}'; sleep 60; done ) > "$LOG/gpu.csv" 2>&1 &
MON=$!
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print int($1 / 1024)}')
SWM=$STABLEWM_HOME
if [ "$VRAM_GB" -ge 70 ]; then  # H100: 75% floors, stage the data for two fast runs
  python -u v2/tools/vram_hold.py 0.80 14 18 900 > "$LOG/vram_hold.log" 2>&1 &
  HOLD=$!
  mkdir -p /dev/shm/swm_pusht/datasets
  cp "$SWM/datasets/pusht_expert_train.h5" /dev/shm/swm_pusht/datasets/ &
  CPT=$!
  ln -sfn "$SWM/checkpoints" /dev/shm/swm_pusht/checkpoints
  DATA_HOME=/dev/shm/swm_pusht
else  # A6000: 10% floors, read from beegfs (the GPU, not the reads, sets the pace)
  python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
  HOLD=$!
  true &
  CPT=$!
  DATA_HOME=$SWM
fi
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS started"; else echo "MPS unavailable: runs will time-slice"; fi
cleanup() {
  kill $HOLD 2>/dev/null
  echo quit | nvidia-cuda-mps-control 2>/dev/null
  kill $MON 2>/dev/null
  rm -rf /dev/shm/swm_pusht
}
export FMJEPA_RUNS=$REPO/v2/runs FMJEPA_WORKERS=5 OMP_NUM_THREADS=2 FMJEPA_PREALLOC_GB=14
BASE="--pred_indep --pred_direct --flow_depth 6 --df_tau_min 0.0 --tau_ctx 1.0 --mse_decay none --pred_mse 0.0 \
--pred_loss x --flow_head seq --enc_fm 1.0 --enc det --pred fm --bs 128 --lr 5e-05 --wd 0.001 --H 3 --K_enc 2 --K_pred 4 \
--data lewm_pusht --sched cos --seed 0 --sr_warmup 0 --flow_beta 0.5 --s0_frac 0.0 --act_lr_mult 1.0 --s_dist logn:-0.5 \
--no_grad_ckpt"

# smoke check: 20 steps with 8,192 projections and a theory measurement (Push-T from beegfs while it is staged)
smoke() {
  rm -rf "$FMJEPA_RUNS/R2Nsmoke_$1"
  TRITON_CACHE_DIR=/tmp/cc/smoke/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/smoke/inductor \
    python -u fmjepa/lewm_fm.py $BASE $2 --name "R2Nsmoke_$1" --lam 2 --sigreg_proj 8192 --epochs 10 \
    --eval_every 1000000 --eval_at 10 --theory_eval --stop_after 20 > "$LOG/smoke_$1.log" 2>&1 \
    && [ -f "$FMJEPA_RUNS/R2Nsmoke_$1/result.json" ] && ! grep -q '"error"' "$FMJEPA_RUNS/R2Nsmoke_$1/theory.jsonl"
}
COMPILE=--compile
if smoke compile --compile; then
  echo "smoke check passed with torch.compile ($(el))"
elif smoke eager ""; then
  COMPILE=""
  echo "smoke check passed without torch.compile ($(el)); compiled smoke failed: $LOG/smoke_compile.log"
else
  tail -40 "$LOG/smoke_compile.log" "$LOG/smoke_eager.log"
  echo "SMOKE CHECK FAILED"
  cleanup
  exit 1
fi
rm -rf "$FMJEPA_RUNS"/R2Nsmoke_*
wait $CPT || { echo "Push-T staging failed"; cleanup; exit 1; }
echo "data ready: $DATA_HOME ($(el))"

COMMON="--epochs 10 --stop_after 35000 --eval_every 1000000 --eval_at 2000,8000,20000 --val_every 1000 --theory_eval --save"
names=(L_seqflow_lam2_proj8192 L_seqflow_lam1.25)
flags=("--lam 2 --sigreg_proj 8192" "--lam 1.25")
pids=()
for k in 0 1; do
  STABLEWM_HOME=$DATA_HOME TRITON_CACHE_DIR=/tmp/cc/$k/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/$k/inductor \
    python -u fmjepa/lewm_fm.py $BASE $COMPILE --name "${names[$k]}" ${flags[$k]} $COMMON > "$LOG/${names[$k]}.log" 2>&1 &
  pids+=($!)
  sleep 45  # let the holder release memory for this run's reservation before the next one starts
done
fail=0
for k in 0 1; do
  if wait "${pids[$k]}"; then
    echo "${names[$k]} done ($(el)): $(grep FINAL "$LOG/${names[$k]}.log" | cut -c1-220)"
  else
    fail=1
    echo "${names[$k]} FAILED (see $LOG/${names[$k]}.log)"
  fi
done
python -u paper/figs/v2/make_r2_noise_fig.py > "$LOG/fig.log" 2>&1 || { fail=1; echo "figure FAILED"; }
cat "$LOG/fig.log"
cleanup
echo "done in $(el), fail=$fail"
exit $fail
