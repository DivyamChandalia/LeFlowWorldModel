#!/bin/bash
# R2 at LeWM's scale, and the measurements for the SIGReg-weight theory (docs/lambda_theory.md); ONE H100 job
# (the user, 2026-12-10: "run the r2 exp ... showing how the loss decreases but model still gets worse also I think that
# applies for r3", "for r2 and r3 put 1 job on 1 h100 with everything there", "I dont think 2 epochs is gonna show what
# we are looking for for r3", "try to minimise comput and reuse the data points we already have").
# R3 needs no new training: the 10-epoch finals P_seqflow_lam0.04 / 0.11 (validation losses every 1,000 steps,
# evaluations every 35k steps, RBF probes) and the 2-epoch screen S_seqflow_lam* already hold it; here they only get
# the theory measurements.
#  0. constants of the training code's SIGReg (kappa, floor, collapse value) and Monte-Carlo checks of its closed form
#     (fmjepa/lambda_theory.py constants), and a smoke check of the training path with --theory_eval (30 steps,
#     evaluations at steps 10 and 20; torch.compile, retried without it if that fails).
#  1. two seq-flow runs side by side under MPS, SIGReg weights 0.5 and 2 (R2), with the 10-epoch finals' command and
#     learning-rate schedule (139,330 steps, bf16), so they compare step for step with P_seqflow_lam0.04 / 0.11:
#     validation losses every 1,000 steps, evaluations + theory measurements at steps 2k, 8k, 20k and the finals'
#     35k / 70k / 105k / end (L_seqflow_lam<lambda>), checkpoints saved; then RBF probes of both (fmjepa/probe_eval.py,
#     the screen's criterion) -> v2/probes/pusht_r2/.
#  2. meanwhile, the theory measurements on saved checkpoints: the 2-epoch screen (S_seqflow_lam 0.01-0.13), the
#     10-epoch Push-T finals (P_*, lambda 0.04 and 0.11, with the 0.11 snapshots) and the teleport finals (TA5_*, 0.16).
#  3. figures and tables: paper/figs/v2/r2r3_losses_vs_quality.*, v2/paper_data/pusht_r2r3.*,
#     paper/figs/v2/lambda_theory.*, v2/paper_data/lambda_theory.*.
# Push-T is staged to /dev/shm (37 GB) for the runs' loaders; the VRAM holder (v2/tools/vram_hold.py) starts once
# both runs are past step 1000, to keep memory above the H100's 75% floor (2 x ~12 GB is below it).
# Attempt 1 (2026-12-10, 2-epoch runs at 0.01 / 0.11 / 0.5 / 2) was cancelled at step ~800 for this plan;
# logs in v2/logs/lodestar.attempt1/.
# usage: bash experiments/v2/lambda_r2r3.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
LOG=$REPO/v2/logs/$1
mkdir -p "$LOG" "$REPO/v2/runs/lambda_theory/ckpt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
el() { echo "$(( ($(date +%s) - t0) / 60 )) min"; }
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader
    free -g | awk '/Mem/ {print "ram_used_gb", $3}'; sleep 60; done ) > "$LOG/gpu.csv" 2>&1 &
MON=$!
SWM=$STABLEWM_HOME
mkdir -p /dev/shm/swm_pusht/datasets
cp "$SWM/datasets/pusht_expert_train.h5" /dev/shm/swm_pusht/datasets/ &
CPT=$!
ln -sfn "$SWM/checkpoints" /dev/shm/swm_pusht/checkpoints
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS started"; else echo "MPS unavailable: runs will time-slice"; fi
HOLD=""
cleanup() {
  [ -n "$HOLD" ] && kill $HOLD 2>/dev/null
  echo quit | nvidia-cuda-mps-control 2>/dev/null
  kill $MON 2>/dev/null
  rm -rf /dev/shm/swm_pusht
}
export FMJEPA_RUNS=$REPO/v2/runs FMJEPA_WORKERS=5 OMP_NUM_THREADS=2
BASE="--pred_indep --pred_direct --flow_depth 6 --df_tau_min 0.0 --tau_ctx 1.0 --mse_decay none --pred_mse 0.0 \
--pred_loss x --flow_head seq --enc_fm 1.0 --enc det --pred fm --bs 128 --lr 5e-05 --wd 0.001 --H 3 --K_enc 2 --K_pred 4 \
--data lewm_pusht --sched cos --seed 0 --sr_warmup 0 --flow_beta 0.5 --s0_frac 0.0 --act_lr_mult 1.0 --s_dist logn:-0.5 \
--no_grad_ckpt"
EVAL_AT=2000,8000,20000,35000,70000,105000

# 0a. SIGReg constants and Monte-Carlo checks of its closed form
python -u fmjepa/lambda_theory.py constants v2/runs/lambda_theory/constants.json > "$LOG/constants.log" 2>&1 \
  || echo "constants FAILED (see $LOG/constants.log)"
head -1 "$LOG/constants.log"
# 0b. smoke check of the training path with theory measurements (reads Push-T from beegfs while it is staged)
smoke() {
  rm -rf "$FMJEPA_RUNS/LTsmoke_$1"
  TRITON_CACHE_DIR=/tmp/cc/smoke/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/smoke/inductor \
    python -u fmjepa/lewm_fm.py $BASE $2 --name "LTsmoke_$1" --lam 0.11 --epochs 2 --eval_every 1000000 \
    --eval_at 10,20 --val_every 10 --theory_eval --stop_after 30 > "$LOG/smoke_$1.log" 2>&1 \
    && [ -f "$FMJEPA_RUNS/LTsmoke_$1/result.json" ] \
    && [ "$(wc -l < "$FMJEPA_RUNS/LTsmoke_$1/theory.jsonl")" -ge 3 ] \
    && ! grep -q '"error"' "$FMJEPA_RUNS/LTsmoke_$1/theory.jsonl"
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
grep -h "theory:" "$LOG"/smoke_*.log | tail -3
rm -rf "$FMJEPA_RUNS"/LTsmoke_*

# 1. the two runs, side by side
wait $CPT || { echo "Push-T staging failed"; cleanup; exit 1; }
echo "staged Push-T to RAM ($(el))"
pids=()
lams=(0.5 2)
for l in "${lams[@]}"; do
  STABLEWM_HOME=/dev/shm/swm_pusht TRITON_CACHE_DIR=/tmp/cc/$l/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/$l/inductor \
    python -u fmjepa/lewm_fm.py $BASE $COMPILE --name "L_seqflow_lam$l" --lam "$l" --epochs 10 --eval_every 1000000 \
    --eval_at $EVAL_AT --val_every 1000 --theory_eval --ckpt_every 5000 --save > "$LOG/L_seqflow_lam$l.log" 2>&1 &
  pids+=($!)
done
echo "started the two runs ($(el))"
# VRAM holder once every run is past step 1000 (compiled, working memory allocated); at most 30 min of waiting
( for i in $(seq 180); do
    n=0; for l in "${lams[@]}"; do grep -q "^it 1000 " "$LOG/L_seqflow_lam$l.log" 2>/dev/null && n=$((n + 1)); done
    [ $n -eq ${#lams[@]} ] && break
    sleep 10
  done
  exec python -u v2/tools/vram_hold.py 0.80 14 14 0 ) > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!

# 2. theory measurements on saved checkpoints (one process at a time, next to the runs)
(
  STABLEWM_HOME=/dev/shm/swm_pusht python -u fmjepa/lambda_theory.py ckpt v2/runs/lambda_theory/ckpt \
    S_seqflow_lam0.11 S_seqflow_lam0.01 S_seqflow_lam0.02 S_seqflow_lam0.04 S_seqflow_lam0.09 S_seqflow_lam0.13 \
    P_seqflow_lam0.04 P_seqflow_lam0.11 P_dfseqflow_lam0.04 P_dfseqflow_lam0.11 \
    P_seqflow_lam0.11_step35000 P_seqflow_lam0.11_step70000 P_seqflow_lam0.11_step105000
  echo "Push-T checkpoints exit $?"
  FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train python -u fmjepa/lambda_theory.py ckpt \
    v2/runs/lambda_theory/ckpt TA5_seqflow_lam0.16 TA5_dfseqflow_lam0.16
  echo "teleport checkpoints exit $?"
) > "$LOG/ckpt_theory.log" 2>&1 &
ANA=$!

fail=0
for k in "${!lams[@]}"; do
  l=${lams[$k]}
  if wait "${pids[$k]}"; then
    echo "lambda $l done ($(el)): $(grep FINAL "$LOG/L_seqflow_lam$l.log" | cut -c1-220)"
  else
    fail=1
    echo "lambda $l FAILED (see $LOG/L_seqflow_lam$l.log)"
  fi
done
wait $ANA
grep -v "Warning\|warn(" "$LOG/ckpt_theory.log" | grep "lam \|FAILED\|exit" | cut -c1-400
grep -q "FAILED" "$LOG/ckpt_theory.log" && echo "some checkpoint measurements failed (see $LOG/ckpt_theory.log)"
grep -h "theory measurement failed" "$LOG"/L_seqflow_lam*.log | head -5

# RBF probes of the R2 finals (the screen's selection criterion; the finals at 0.04 / 0.11 have theirs in v2/probes/pusht_final)
STABLEWM_HOME=/dev/shm/swm_pusht python -u fmjepa/probe_eval.py v2/probes/pusht_r2 L_seqflow_lam0.5 L_seqflow_lam2 \
  > "$LOG/probes_r2.log" 2>&1 || { fail=1; echo "RBF probes FAILED (see $LOG/probes_r2.log)"; }
grep "score" "$LOG/probes_r2.log" | grep -v "Warning\|warn(" | tee "$LOG/probe_table_r2.txt"

# 3. figures and tables
python -u paper/figs/v2/make_r2r3_fig.py > "$LOG/fig_r2r3.log" 2>&1 || { fail=1; echo "R2/R3 figure FAILED"; }
cat "$LOG/fig_r2r3.log"
python -u paper/figs/v2/make_lambda_theory_fig.py > "$LOG/fig_theory.log" 2>&1 || { fail=1; echo "theory figure FAILED"; }
cat "$LOG/fig_theory.log"
cleanup
echo "done in $(el), fail=$fail"
exit $fail
