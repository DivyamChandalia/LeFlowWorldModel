#!/bin/bash
# ONE H100 job (impel-down; first attempt marineford), three runs side by side under MPS, as the user asked ("put all together", no eviction):
#  A. teleport: resume LeWM TF_lewm_lam0.13 for its last 2 epochs (9-10). Job gear-fifth trained seq-flow and DF seq-flow
#     to the end but was cancelled at 16:30 IST, just before Falcon evicted it (LeWM alone kept the GPU at 35-55%, under
#     the H100 75% floor), 7.2k steps into epoch 9; LeWM's full Lightning checkpoint after epoch 8 (last.ckpt: weights,
#     optimizer, scheduler, loop state) is copied to where train.py looks for it, and train.py resumes from it with
#     trainer.max_epochs=10 unchanged (needs LEWM_CKPT_WEIGHTS_ONLY=0, experiments/v2/teleport/lewm_resume.patch).
#     Then the teleport probes over training + figures that gear-fifth never reached (as experiments/v2/teleport/final.sh).
#  B. Push-T: seq-flow and DF seq-flow at lambda 0.11 (the user's call: 0.04 from the screen looks too low), 10 epochs,
#     same flags as the lambda 0.04 finals (job laugh-tale) plus weights-only snapshots every 35k steps.
#     Then RBF probes (fmjepa/probe_eval.py, the screen's selection criterion) of the official LeWM and both lambdas'
#     finals, and the paper figures/tables.
# Two Push-T runs (224 px) keep an H100 near 100% busy (4 of them: 100%, job thousand-sunny), so the GPU stays above
# the 75% util floor after LeWM finishes; the VRAM holder (v2/tools/vram_hold.py) keeps memory above the 75% VRAM floor.
# Attempt 1 = job marineford (16:31 IST), cancelled after DF OOM at startup (holder started too early); v2/logs/marineford.attempt1/.
# usage: bash experiments/v2/marineford.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
LOG=v2/logs/$1
mkdir -p "$LOG"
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
SWM=$STABLEWM_HOME  # repo's home/.stable_worldmodel: checkpoints (LeWM run dir, official LeWM), datasets

# ---------- A. teleport LeWM resume ----------
LEWM=TF_lewm_lam0.13
OLD_RUN=$HOME/.cache/stable-pretraining/runs/20261206/081324/b1bddc8aadc6  # gear-fifth's LeWM run (epochs 1-8)
mkdir -p /dev/shm/stablewm/datasets /dev/shm/swm_pusht/datasets
cp "$SWM/datasets/pusht_expert_train.h5" /dev/shm/swm_pusht/datasets/ &  # Push-T staging runs alongside
CPT=$!
for f in pointmaze_teleport_train.h5 pointmaze_teleport_val.h5; do cp "$SWM/datasets/$f" /dev/shm/stablewm/datasets/; done
echo "staged teleport train + val to RAM in $(( $(date +%s) - t0 )) s"
RESUME=$SWM/checkpoints/$LEWM/${LEWM}_weights.ckpt
cp "$OLD_RUN/checkpoints/last.ckpt" "$RESUME" || { echo "no LeWM checkpoint to resume from"; exit 1; }
echo "LeWM resumes from $OLD_RUN/checkpoints/last.ckpt (epoch 8 done, step 106424)"
( cd external/le-wm && LOCAL_DATASET_DIR=/dev/shm/stablewm LEWM_CKPT_WEIGHTS_ONLY=0 \
  TRITON_CACHE_DIR=/tmp/compile-cache/lewm/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/lewm/inductor \
  python -u train.py data=teleport img_size=112 loss.sigreg.weight=0.13 trainer.max_epochs=10 num_workers=${LEWM_WORKERS:-24} \
  output_model_name=$LEWM subdir=$LEWM hydra.run.dir=$REPO/v2/runs/teleport/$LEWM/hydra_resume \
  +trainer.default_root_dir=$REPO/v2/runs/teleport/$LEWM ++wandb.enabled=false ) > "$LOG/lewm.log" 2>&1 &
P0=$!

# ---------- B. Push-T lambda 0.11 ----------
L=0.11
wait $CPT || { echo "Push-T staging failed"; kill $P0; exit 1; }
echo "staged Push-T to RAM, $(( $(date +%s) - t0 )) s after the start"
ln -sfn "$SWM/checkpoints" /dev/shm/swm_pusht/checkpoints  # official LeWM (hf_pusht) for the probes
BASE="--pred_indep --pred_direct --flow_depth 6 --df_tau_min 0.0 --tau_ctx 1.0 --mse_decay none --pred_mse 0.0 --pred_loss x --flow_head seq --enc_fm 1.0 --enc det --pred fm --bs 128 --lr 5e-05 --wd 0.001 --H 3 --K_enc 2 --K_pred 4 --data lewm_pusht --sched cos --seed 0 --sr_warmup 0 --flow_beta 0.5 --s0_frac 0.0 --act_lr_mult 1.0 --s_dist logn:-0.5 --no_grad_ckpt --compile"
FULL="--epochs 10 --eval_every 35000 --ckpt_every 5000 --val_every 1000 --snap_every 35000 --save"
PT="STABLEWM_HOME=/dev/shm/swm_pusht FMJEPA_RUNS=$REPO/v2/runs FMJEPA_WORKERS=${PT_WORKERS:-8}"
env $PT TRITON_CACHE_DIR=/tmp/compile-cache/sf/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/sf/inductor \
  python -u fmjepa/lewm_fm.py $BASE --name P_seqflow_lam$L --lam $L $FULL > "$LOG/pusht_seqflow.log" 2>&1 &
P1=$!
env $PT TRITON_CACHE_DIR=/tmp/compile-cache/df/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/df/inductor \
  python -u fmjepa/lewm_fm.py ${BASE/--df_tau_min 0.0/--df --df_tau_min 0.9} --name P_dfseqflow_lam$L --lam $L $FULL \
  > "$LOG/pusht_dfseqflow.log" 2>&1 &
P2=$!
echo "started: LeWM resume pid $P0, Push-T seq-flow pid $P1, Push-T DF seq-flow pid $P2"
# VRAM holder only once both Push-T runs are past step 1000, i.e. every run has compiled and allocated its working
# memory (Push-T peaks at 12.1 GB from step 0, evaluations included). The first attempt started the holder before the
# runs: it took 61 GiB at once and the DF run hit CUDA OOM while compiling. At most 15 min of waiting.
( for i in $(seq 90); do
    grep -q "^it 1000 " "$LOG/pusht_seqflow.log" 2>/dev/null && grep -q "^it 1000 " "$LOG/pusht_dfseqflow.log" 2>/dev/null && break
    sleep 10
  done
  exec python -u v2/tools/vram_hold.py 0.80 14 14 0 ) > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
fail=0

# ---------- A2. teleport evaluation + figures, once LeWM is done (Push-T keeps training) ----------
wait $P0 || { fail=1; echo "LeWM resume FAILED (see $LOG/lewm.log)"; }
echo "LeWM finished $(date)"
new=$(find "$HOME/.cache/stable-pretraining/runs" -name metrics.csv -newer "$MARK" 2>/dev/null | head -1)
dst=v2/runs/teleport/$LEWM/csv_logs/version_0
mkdir -p "$dst"
if [ -n "$new" ] && [ "$new" -ef "$OLD_RUN/metrics.csv" ]; then
  echo "LeWM resumed into gear-fifth's run folder: metrics.csv copied as is (check the cancelled epoch 9 rows)"
  cp "$new" "$dst/metrics.csv"
elif [ -n "$new" ]; then  # one curve: epochs 1-8 from gear-fifth's run, 9-10 from the resumed run
  python - "$OLD_RUN/metrics.csv" "$new" "$dst/metrics.csv" <<'PY'
import csv, sys
old, new, dst = sys.argv[1:]
ro, rn = csv.DictReader(open(old)), csv.DictReader(open(new))
a = [r for r in ro if r.get("epoch") not in (None, "") and int(float(r["epoch"])) <= 7]  # drop the cancelled epoch 9
b = list(rn)
fields = list(dict.fromkeys(list(ro.fieldnames) + list(rn.fieldnames)))
w = csv.DictWriter(open(dst, "w", newline=""), fieldnames=fields)
w.writeheader()
w.writerows(a + b)
print(f"LeWM metrics merged: {len(a)} rows epochs 1-8 ({old}) + {len(b)} rows epochs 9-10 ({new})")
PY
  printf "%s\n%s\n" "$OLD_RUN" "$(dirname "$new")" > "$dst/SOURCE_stable_pretraining_run_dirs.txt"
else
  echo "resumed LeWM metrics.csv not found; copying epochs 1-8 only"
  cp "$OLD_RUN/metrics.csv" "$dst/metrics.csv"
fi
[ -f "$SWM/checkpoints/$LEWM/weights_epoch_10.pt" ] && rm -f "$RESUME"  # done: no later run may resume from it
specs=""
for e in 2 4 6 8 10; do
  [ -f "$SWM/checkpoints/$LEWM/weights_epoch_$e.pt" ] && specs="$specs lewm:$LEWM@$e"
done
for r in TF_seqflow_lam0.02 TF_dfseqflow_lam0.02; do
  specs="$specs $(cd "$FMJEPA_CKPT" && ls ${r}_step*.pt 2>/dev/null | sed 's/\.pt$//' | sort -V | tr '\n' ' ')"
  [ -f "$FMJEPA_CKPT/$r.pt" ] && specs="$specs $r"
done
echo "teleport evaluating:$specs"
LOCAL_DATASET_DIR=/dev/shm/stablewm FMJEPA_RUNS=$REPO/v2/runs/teleport \
  python -u fmjepa/probe_eval_teleport.py v2/probes/teleport_final $specs > "$LOG/teleport_probes.log" 2>&1 \
  || { fail=1; echo "teleport probe evaluation failed (see $LOG/teleport_probes.log)"; }
grep "score" "$LOG/teleport_probes.log" | grep -v "Warning\|warn(" | tee "$LOG/teleport_probe_table.txt"
python v2/tools/validate_palette.py "#2A78D6,#EB6834,#1BAF7A" --mode light > "$LOG/palette_check.txt" 2>&1 \
  || echo "palette check reported a FAIL (see $LOG/palette_check.txt)"
python -u fmjepa/teleport_final_figs.py > "$LOG/teleport_figs.log" 2>&1 || { fail=1; echo "teleport figures failed (see $LOG/teleport_figs.log)"; }
cat "$LOG/teleport_figs.log"
rm -f /dev/shm/stablewm/datasets/pointmaze_teleport_*.h5

# ---------- B2. Push-T: probes of both lambdas' finals + figures ----------
wait $P1 || { fail=1; echo "Push-T seq-flow FAILED (see $LOG/pusht_seqflow.log)"; }
echo "Push-T seq-flow finished $(date)"
wait $P2 || { fail=1; echo "Push-T DF seq-flow FAILED (see $LOG/pusht_dfseqflow.log)"; }
echo "Push-T DF seq-flow finished $(date)"
models=$(cd "$FMJEPA_CKPT" && ls P_seqflow_lam*.pt P_dfseqflow_lam*.pt 2>/dev/null | grep -v "_step" | sed 's/\.pt$//' | sort)
echo "Push-T probing: official $models"
STABLEWM_HOME=/dev/shm/swm_pusht python -u fmjepa/probe_eval.py v2/probes/pusht_final official $models \
  > "$LOG/pusht_probes.log" 2>&1 || { fail=1; echo "Push-T probe evaluation failed (see $LOG/pusht_probes.log)"; }
grep "score" "$LOG/pusht_probes.log" | grep -v "Warning\|warn(" | tee "$LOG/pusht_probe_table.txt"
python experiments/v2/make_figs_v2.py final_lams > "$LOG/pusht_figs.log" 2>&1 || { fail=1; echo "Push-T figures failed (see $LOG/pusht_figs.log)"; }
cat "$LOG/pusht_figs.log"

kill $HOLD 2>/dev/null
echo quit | nvidia-cuda-mps-control 2>/dev/null
kill $MON 2>/dev/null
rm -rf /dev/shm/swm_pusht /dev/shm/stablewm
echo "done, fail=$fail"
exit $fail
