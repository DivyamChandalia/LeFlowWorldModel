#!/bin/bash
# Push-T planning with 500 starts and ONE Euler step (K_pred = 1) for seq-flow and DF seq-flow (the user, 2026-12-08:
# "if it is k 4 check what metrics you would get with k of 1"). Identical to experiments/v2/pusht_planning500.sh (job
# arlong-park, K_pred 4) except K: the K=1 exports are byte-identical copies of loguetown's fmplan_* weights with
# "K_pred": 1 in config.json (fmjepa/plan_lewm.py reads K_pred from it; one common-random-number noise draw per CEM
# candidate set, as before). LeWM's eval.py and protocol unchanged except eval.num_eval=500 (seed 42: the same 500 starts
# as arlong-park). The official LeWM is not rerun: arlong-park's log is copied in, so the table compares every model on
# the same starts (Wilson interval, exact McNemar against LeWM).
# ONE 2080 Ti job (the user, 2026-12-08: "can this be run on 1 2080ti on fp32"); the planning path has no autocast, so it
# runs in float32 on any GPU, as arlong-park did on its A6000 (TF32 is enabled only in training). The two evaluations run
# at once (~1.5 GB of GPU memory together on arlong-park; eval.py keeps each run's video frames in RAM, ~4-8 GB each).
# Smoke check first: seq-flow K=1 with 4 starts (stop on failure).
# Outputs: v2/paper_data/pusht_planning_500_k1.{csv,md}, paper/figs/v2/pusht_planning_500_k1.{pdf,png}, logs in v2/logs/NAME.
# usage: bash experiments/v2/pusht_planning500_k1.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
LOG=$REPO/v2/logs/$1
mkdir -p "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; free -g | awk '/Mem/ {print "ram_used_gb", $3}'; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
# VRAM holder (Falcon's VRAM floor): it grows only when use is > 4 GiB below its target, so on a small GPU the target
# must be higher (2080 Ti, 11 GiB: 0.5 x 11 = 5.5 GiB target, 4 GiB reserve; the evaluations use ~1.5 GiB)
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print int($1 / 1024)}')
if [ "$VRAM_GB" -lt 20 ]; then HOLD_ARGS="0.5 4 4 0"; else HOLD_ARGS="0.25 8 8 0"; fi
python -u v2/tools/vram_hold.py $HOLD_ARGS > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
SW=$STABLEWM_HOME
REF=$REPO/v2/logs/arlong-park/plan_official.log
[ -f "$REF" ] || { echo "missing $REF (job arlong-park)"; cleanup; exit 1; }

# 0. K=1 exports: same weights, K_pred 1
for r in P_seqflow_lam0.11 P_dfseqflow_lam0.11; do
  src=$SW/checkpoints/fmplan_$r
  dst=$SW/checkpoints/fmplan_${r}_K1
  [ -f "$src/weights.pt" ] || { echo "missing export fmplan_$r (job loguetown)"; cleanup; exit 1; }
  mkdir -p "$dst"
  cp "$src/weights.pt" "$dst/weights.pt"
  python - "$src/config.json" "$dst/config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
assert c["K_pred"] == 4, c["K_pred"]
c["K_pred"] = 1
json.dump(c, open(sys.argv[2], "w"), indent=1)
print(sys.argv[2], "K_pred", c["K_pred"])
EOF
  cmp -s "$src/weights.pt" "$dst/weights.pt" || { echo "weights copy differs for $r"; cleanup; exit 1; }
done

export OMP_NUM_THREADS=4
EV="python -u eval.py --config-name=pusht.yaml +cache_dir=null"
cd external/le-wm

# 1. smoke check: 4 starts, seq-flow K=1
if PYTHONPATH=$REPO $EV policy=fmplan_P_seqflow_lam0.11_K1/weights.pt eval.num_eval=4 > "$LOG/smoke_seqflow_k1.log" 2>&1 \
   && grep -q "'success_rate'" "$LOG/smoke_seqflow_k1.log"; then
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min: seq-flow K=1 $(grep -o "'success_rate': [0-9.]*" "$LOG/smoke_seqflow_k1.log" | tail -1)"
else
  tail -30 "$LOG/smoke_seqflow_k1.log"
  echo "SMOKE CHECK FAILED"
  cleanup
  exit 1
fi

# 2. the two 500-start evaluations at once (log names as the table script expects; official copied from arlong-park)
fail=0
N="eval.num_eval=500"
cp "$REF" "$LOG/plan_official.log"
PYTHONPATH=$REPO $EV policy=fmplan_P_seqflow_lam0.11_K1/weights.pt $N > "$LOG/plan_P_seqflow_lam0.11.log" 2>&1 &
P_SF=$!
PYTHONPATH=$REPO $EV policy=fmplan_P_dfseqflow_lam0.11_K1/weights.pt $N > "$LOG/plan_P_dfseqflow_lam0.11.log" 2>&1 \
  || { fail=1; echo "DF K=1 planning FAILED (see $LOG/plan_P_dfseqflow_lam0.11.log)"; }
echo "DF seq-flow K=1: $(grep -o "'success_rate': [0-9.]*" "$LOG/plan_P_dfseqflow_lam0.11.log" | tail -1) ($(( ($(date +%s) - t0) / 60 )) min)"
wait $P_SF || { fail=1; echo "seq-flow K=1 planning FAILED (see $LOG/plan_P_seqflow_lam0.11.log)"; }
echo "seq-flow K=1: $(grep -o "'success_rate': [0-9.]*" "$LOG/plan_P_seqflow_lam0.11.log" | tail -1) ($(( ($(date +%s) - t0) / 60 )) min)"

# 3. table + figure (v2/paper_data/pusht_planning_500_k1.*, paper/figs/v2/pusht_planning_500_k1.*)
cd "$REPO"
python -u experiments/v2/pusht_planning_table.py "$LOG" pusht_planning_500_k1 2>&1 | tee "$LOG/table.log" \
  || { fail=1; echo "table/figure FAILED"; }
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
