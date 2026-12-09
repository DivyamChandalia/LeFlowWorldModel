#!/bin/bash
# Finish TA5_lewm_lam0.13 on ONE A6000 (the user, 2026-12-07: keep the H100 job elbaf running and "once 2 finish you can
# switch the remaining job to 1 a6000"). elbaf trained seq-flow + DF (TA5_*seqflow_lam0.16, done) and LeWM side by side;
# it was cancelled right after a LeWM epoch checkpoint, so LeWM alone would not sit under the H100's 75% util floor.
# LeWM resumes from that full Lightning checkpoint (last.ckpt: weights, optimizer, scheduler, loop state), copied to
# where train.py looks for it, with LEWM_CKPT_WEIGHTS_ONLY=0 (experiments/v2/teleport/lewm_resume.patch), the same
# flags and trainer.max_epochs=10, exactly as job impel-down resumed TF_lewm_lam0.13. Then, in the same job:
#   probes + branching every 2 epochs for the three TA5 models (true actions) -> v2/probes/teleport_final_ar5/
#   figures / tables for the decision-rate set (TELE_SET=ar5 -> ar5_*) and the original set (final_*, fixed ES)
#   env OLD_RUN (required)  the stable-pretraining run folder of elbaf's LeWM run (holds checkpoints/last.ckpt)
#       E_DONE  (required)  epochs completed in that checkpoint (its metrics rows up to E_DONE - 1 are kept)
# usage: OLD_RUN=... E_DONE=... bash experiments/v2/teleport/resume_ar5.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
LOG=v2/logs/$1
mkdir -p "$LOG" /dev/shm/stablewm/datasets
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
MARK=$LOG/.start_marker
touch "$MARK"
t0=$(date +%s)
SWM=$STABLEWM_HOME
LEWM=TA5_lewm_lam0.13
: "${OLD_RUN:?set OLD_RUN}" "${E_DONE:?set E_DONE}"
[ -f "$OLD_RUN/checkpoints/last.ckpt" ] || { echo "no checkpoint in $OLD_RUN"; exit 1; }
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
for f in pointmaze_teleport_ar5_train.h5 pointmaze_teleport_ar5_val.h5; do cp "$SWM/datasets/$f" /dev/shm/stablewm/datasets/; done
echo "staged ar5 train + val to RAM in $(( $(date +%s) - t0 )) s"
export LOCAL_DATASET_DIR=/dev/shm/stablewm
export FMJEPA_RUNS=$REPO/v2/runs/teleport
RESUME=$SWM/checkpoints/$LEWM/${LEWM}_weights.ckpt
cp "$OLD_RUN/checkpoints/last.ckpt" "$RESUME" || { echo "copying the checkpoint failed"; exit 1; }
echo "LeWM resumes from $OLD_RUN/checkpoints/last.ckpt (epochs done: $E_DONE)"
( cd external/le-wm && LEWM_CKPT_WEIGHTS_ONLY=0 \
  TRITON_CACHE_DIR=/tmp/compile-cache/lewm/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/lewm/inductor \
  python -u train.py data=teleport_ar5 img_size=112 loss.sigreg.weight=0.13 trainer.max_epochs=10 \
  num_workers=${LEWM_WORKERS:-12} output_model_name=$LEWM subdir=$LEWM hydra.run.dir=$REPO/v2/runs/teleport/$LEWM/hydra_resume \
  +trainer.default_root_dir=$REPO/v2/runs/teleport/$LEWM ++wandb.enabled=false ) > "$LOG/lewm.log" 2>&1
st=$?
fail=0
[ $st -eq 0 ] || { fail=1; echo "LeWM resume exited with $st (see $LOG/lewm.log)"; }
grep -q "Restored all states" "$LOG/lewm.log" && echo "LeWM restored all states" || echo "WARNING: no 'Restored all states' in lewm.log"
echo "LeWM finished $(date) ($(( ($(date +%s) - t0) / 60 )) min), weights: $(ls "$SWM/checkpoints/$LEWM" | tr '\n' ' ')"
[ -f "$SWM/checkpoints/$LEWM/weights_epoch_10.pt" ] || fail=1

# one loss curve: elbaf's rows for epochs < E_DONE + the resumed run's
new=$(find "$HOME/.cache/stable-pretraining/runs" -name metrics.csv -newer "$MARK" 2>/dev/null | head -1)
dst=v2/runs/teleport/$LEWM/csv_logs/version_0
mkdir -p "$dst"
if [ -n "$new" ] && ! [ "$new" -ef "$OLD_RUN/metrics.csv" ]; then
  python - "$OLD_RUN/metrics.csv" "$new" "$dst/metrics.csv" "$E_DONE" <<'PY'
import csv, sys
old, new, dst, e_done = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
ro, rn = csv.DictReader(open(old)), csv.DictReader(open(new))
a = [r for r in ro if r.get("epoch") not in (None, "") and int(float(r["epoch"])) < e_done]
b = list(rn)
fields = list(dict.fromkeys(list(ro.fieldnames) + list(rn.fieldnames)))
w = csv.DictWriter(open(dst, "w", newline=""), fieldnames=fields)
w.writeheader()
w.writerows(a + b)
print(f"LeWM metrics merged: {len(a)} rows epochs < {e_done} ({old}) + {len(b)} rows ({new})")
PY
  printf "%s\n%s\n" "$OLD_RUN" "$(dirname "$new")" > "$dst/SOURCE_stable_pretraining_run_dirs.txt"
elif [ -f "$OLD_RUN/metrics.csv" ]; then
  echo "resumed into the same run folder (or no new metrics.csv): copying $OLD_RUN/metrics.csv"
  cp "$OLD_RUN/metrics.csv" "$dst/metrics.csv"
fi
[ -f "$SWM/checkpoints/$LEWM/weights_epoch_10.pt" ] && rm -f "$RESUME"  # done: no later run may resume from it

specs=""
for e in 2 4 6 8 10; do
  [ -f "$SWM/checkpoints/$LEWM/weights_epoch_$e.pt" ] && specs="$specs lewm:$LEWM@$e"
done
for r in TA5_seqflow_lam0.16 TA5_dfseqflow_lam0.16; do
  specs="$specs $(cd "$FMJEPA_CKPT" && ls ${r}_step*.pt 2>/dev/null | sed 's/\.pt$//' | sort -V | tr '\n' ' ')"
  [ -f "$FMJEPA_CKPT/$r.pt" ] && specs="$specs $r"
done
echo "evaluating:$specs"
FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train python -u fmjepa/probe_eval_teleport.py \
  v2/probes/teleport_final_ar5 $specs > "$LOG/probes.log" 2>&1 || { fail=1; echo "ar5 probe evaluation failed (see $LOG/probes.log)"; }
grep "score" "$LOG/probes.log" | grep -v "Warning\|warn(" | tee "$LOG/probe_table.txt"
TELE_SET=ar5 python -u fmjepa/teleport_final_figs.py > "$LOG/figs_ar5.log" 2>&1 || { fail=1; echo "ar5 figures failed"; }
python -u fmjepa/teleport_final_figs.py > "$LOG/figs_old.log" 2>&1 || { fail=1; echo "old-data figures failed"; }
grep -v "Warning\|warn(" "$LOG/figs_ar5.log" | tail -8
kill $HOLD $MON 2>/dev/null
rm -f /dev/shm/stablewm/datasets/pointmaze_teleport_ar5_*.h5
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
