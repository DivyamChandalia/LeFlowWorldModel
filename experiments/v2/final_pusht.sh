#!/bin/bash
# Push-T final models, ONE 2x A6000 job, run after the 2-epoch lambda screen (job water-seven):
#  1. RBF-probe the screen checkpoints S_seqflow_lam* and the official LeWM (fmjepa/probe_eval.py) and pick lambda by
#     the score fixed in advance: mean test R^2 over agent position, block position and block angle on real-frame
#     latents; among runs within 0.005 of the best score, the lowest 5-step rollout block-position error wins.
#  2. Train seq-flow (P_seqflow_lam<L>) and
#  3. DF seq-flow (history noising, tau ~ U(0.9, 1), P_dfseqflow_lam<L>) at that lambda for 10 epochs,
#     at the same time, seq-flow on GPU 0 and DF seq-flow on GPU 1.
# usage: bash experiments/v2/final_pusht.sh LOGNAME     env: STAGE_DATA=1 copies the dataset to /dev/shm first
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=v2/logs/$1
mkdir -p "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
if [ "${STAGE_DATA:-0}" = 1 ]; then
  ORIG=$STABLEWM_HOME
  mkdir -p /dev/shm/stablewm/datasets
  t0=$(date +%s); cp "$ORIG/datasets/pusht_expert_train.h5" /dev/shm/stablewm/datasets/
  echo "staged dataset to RAM in $(( $(date +%s) - t0 )) s"
  ln -s "$ORIG/checkpoints" /dev/shm/stablewm/checkpoints  # official LeWM (hf_pusht) for the probes
  export STABLEWM_HOME=/dev/shm/stablewm
fi
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
export TRITON_CACHE_DIR=/tmp/compile-cache/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/inductor

# 1. probes and lambda choice
models=$(cd "$FMJEPA_CKPT" && ls S_seqflow_lam*.pt 2>/dev/null | sed 's/\.pt$//' | sort)
echo "screen checkpoints: $models"
[ -n "$models" ] || { echo "no screen checkpoints found"; kill $MON; exit 1; }
CUDA_VISIBLE_DEVICES=0 python -u fmjepa/probe_eval.py v2/probes/pusht_screen official $models > "$LOG/probes.log" 2>&1 \
  || { echo "probe evaluation failed (see $LOG/probes.log)"; kill $MON; exit 1; }
grep -v "Warning\|warn(" "$LOG/probes.log" | grep "score" | tee "$LOG/probe_table.txt"
LAM=$(python - <<'PY'
import glob, json
rs = [json.load(open(f)) for f in glob.glob("v2/probes/pusht_screen/S_seqflow_lam*.json")]
top = max(r["score"] for r in rs)
near = [r for r in rs if r["score"] >= top - 0.005]
best = min(near, key=lambda r: r["rollout"]["h5"]["block_err"])
print(best["model"].split("lam")[1])
PY
)
[ -n "$LAM" ] || { echo "lambda choice failed"; kill $MON; exit 1; }
echo "chosen lambda: $LAM" | tee "$LOG/chosen_lambda.txt"
# paper figures and tables for the screen (non-fatal): palette check first (dataviz six checks)
python v2/tools/validate_palette.py "#2A78D6,#EB6834,#1BAF7A" --mode light > "$LOG/palette_check.txt" 2>&1 \
  || echo "palette check reported a FAIL (see $LOG/palette_check.txt)"
python experiments/v2/make_figs_v2.py screen > "$LOG/figs_screen.log" 2>&1 || echo "screen figures failed (see $LOG/figs_screen.log)"

# 2-3. full training at the chosen lambda (flags as the screen runs; DF adds history noising)
BASE="--pred_indep --pred_direct --flow_depth 6 --df_tau_min 0.0 --tau_ctx 1.0 --mse_decay none --pred_mse 0.0 --pred_loss x --flow_head seq --enc_fm 1.0 --enc det --pred fm --bs 128 --lr 5e-05 --wd 0.001 --H 3 --K_enc 2 --K_pred 4 --data lewm_pusht --sched cos --seed 0 --sr_warmup 0 --flow_beta 0.5 --s0_frac 0.0 --act_lr_mult 1.0 --s_dist logn:-0.5 --no_grad_ckpt --compile"
FULL="--epochs 10 --eval_every 35000 --ckpt_every 5000 --val_every 1000 --save"
# one run per GPU, each with its own compile cache
CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR=/tmp/compile-cache/sf/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/sf/inductor \
  python -u fmjepa/lewm_fm.py $BASE --name "P_seqflow_lam$LAM" --lam "$LAM" $FULL > "$LOG/seqflow.log" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 TRITON_CACHE_DIR=/tmp/compile-cache/df/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/df/inductor \
  python -u fmjepa/lewm_fm.py ${BASE/--df_tau_min 0.0/--df --df_tau_min 0.9} --name "P_dfseqflow_lam$LAM" --lam "$LAM" $FULL \
  > "$LOG/dfseqflow.log" 2>&1 &
P2=$!
fail=0
wait $P1 || fail=1
echo "seq-flow done (fail=$fail)"
wait $P2 || fail=1
echo "DF seq-flow done (fail=$fail)"
python experiments/v2/make_figs_v2.py final > "$LOG/figs_final.log" 2>&1 || echo "final figures failed (see $LOG/figs_final.log)"
kill $MON
exit $fail
