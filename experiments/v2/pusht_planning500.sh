#!/bin/bash
# Push-T planning with 500 starts (the user, 2026-12-07: "for pusht do the 500 episode eval"), for the models of the
# 50-start job loguetown (the user's choice of 2026-12-06: lambda 0.11 finals): official LeWM (HF quentinll/lewm-pusht),
# seq-flow P_seqflow_lam0.11 and DF seq-flow P_dfseqflow_lam0.11 through loguetown's fmplan_* exports (same weights;
# fmjepa/plan_lewm.py: LeWM's rollout and cost, K_pred 4, one common-random-number noise draw per CEM candidate set).
# LeWM's eval.py and protocol unchanged except eval.num_eval=500: 500 starts drawn with seed 42 (a new set, the same for
# every model), goal 25 steps ahead, budget 50, CEM 300 x 30, horizon 5, receding horizon 5.
# ONE A6000 job. eval.py keeps every episode's video frames in RAM until the end (~4-8 GB per 500-start evaluation), so at
# most two evaluations run at once: official LeWM and seq-flow start together, DF when the official run ends.
# Smoke check first: official LeWM and seq-flow with 4 starts (stop on failure).
# Videos of the 50-start runs are moved to videos_loguetown/ first (eval.py writes its videos into the same folders).
# usage: bash experiments/v2/pusht_planning500.sh LOGNAME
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
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
SW=$STABLEWM_HOME
for d in "$SW" "$SW/fmplan_P_seqflow_lam0.11" "$SW/fmplan_P_dfseqflow_lam0.11"; do
  if ls "$d"/*.mp4 > /dev/null 2>&1; then mkdir -p "$d/videos_loguetown" && mv "$d"/*.mp4 "$d/videos_loguetown/"; fi
done
for r in P_seqflow_lam0.11 P_dfseqflow_lam0.11; do
  [ -f "$SW/checkpoints/fmplan_$r/weights.pt" ] || { echo "missing export fmplan_$r (job loguetown)"; cleanup; exit 1; }
done
export OMP_NUM_THREADS=4
EV="python -u eval.py --config-name=pusht.yaml +cache_dir=null"
cd external/le-wm

# 0. smoke check: 4 starts, official LeWM and seq-flow
if PYTHONPATH=$REPO $EV policy=hf_pusht eval.num_eval=4 > "$LOG/smoke_official.log" 2>&1 \
   && PYTHONPATH=$REPO $EV policy=fmplan_P_seqflow_lam0.11/weights.pt eval.num_eval=4 > "$LOG/smoke_seqflow.log" 2>&1 \
   && grep -q "'success_rate'" "$LOG/smoke_official.log" && grep -q "'success_rate'" "$LOG/smoke_seqflow.log"; then
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min: official $(grep -o "'success_rate': [0-9.]*" "$LOG/smoke_official.log" | tail -1), seq-flow $(grep -o "'success_rate': [0-9.]*" "$LOG/smoke_seqflow.log" | tail -1)"
else
  tail -30 "$LOG/smoke_official.log" "$LOG/smoke_seqflow.log"
  echo "SMOKE CHECK FAILED"
  cleanup
  exit 1
fi

# 1. the three 500-start evaluations, at most two at once
fail=0
N="eval.num_eval=500"
PYTHONPATH=$REPO $EV policy=fmplan_P_seqflow_lam0.11/weights.pt $N > "$LOG/plan_P_seqflow_lam0.11.log" 2>&1 &
P_SF=$!
PYTHONPATH=$REPO $EV policy=hf_pusht $N > "$LOG/plan_official.log" 2>&1 \
  || { fail=1; echo "official LeWM planning FAILED (see $LOG/plan_official.log)"; }
echo "official LeWM: $(grep -o "'success_rate': [0-9.]*" "$LOG/plan_official.log" | tail -1) ($(( ($(date +%s) - t0) / 60 )) min)"
PYTHONPATH=$REPO $EV policy=fmplan_P_dfseqflow_lam0.11/weights.pt $N > "$LOG/plan_P_dfseqflow_lam0.11.log" 2>&1 \
  || { fail=1; echo "DF planning FAILED (see $LOG/plan_P_dfseqflow_lam0.11.log)"; }
echo "DF seq-flow: $(grep -o "'success_rate': [0-9.]*" "$LOG/plan_P_dfseqflow_lam0.11.log" | tail -1) ($(( ($(date +%s) - t0) / 60 )) min)"
wait $P_SF || { fail=1; echo "seq-flow planning FAILED (see $LOG/plan_P_seqflow_lam0.11.log)"; }
echo "seq-flow: $(grep -o "'success_rate': [0-9.]*" "$LOG/plan_P_seqflow_lam0.11.log" | tail -1) ($(( ($(date +%s) - t0) / 60 )) min)"

# 2. table + figure (v2/paper_data/pusht_planning_500.*, paper/figs/v2/pusht_planning_500.*)
cd "$REPO"
python -u experiments/v2/pusht_planning_table.py "$LOG" pusht_planning_500 2>&1 | tee "$LOG/table.log" \
  || { fail=1; echo "table/figure FAILED"; }
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
