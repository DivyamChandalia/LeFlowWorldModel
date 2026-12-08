#!/bin/bash
# Push-T planning, ONE A6000 job (loguetown), the user's choice of 2026-12-06: lambda 0.11 finals only, LeWM's own
# protocol (50 starts). LeWM's eval.py unchanged (external/le-wm/config/eval/pusht.yaml: 50 starts drawn with seed 42,
# goal 25 steps ahead, budget 50, CEM 300 samples x 30 iterations, horizon 5, receding horizon 5), for
#   official LeWM   HF quentinll/lewm-pusht (checkpoints/hf_pusht); 94% (47/50) in job wano-kuni, rerun here so all
#                   three models use the same code and package versions
#   seq-flow        P_seqflow_lam0.11    } exported by fmjepa/plan_lewm.py: LeWM's rollout and cost (last predicted
#   DF seq-flow     P_dfseqflow_lam0.11  } latent vs goal latent), our encode/predict, K_pred 4 (as trained), one
#                                          common-random-number noise draw shared by every CEM candidate; BN statistics
#                                          recomputed with the final weights (as for the probes)
# The three evaluations run one after another (each eval.py runs 50 environments). Then the table and figure
# (experiments/v2/pusht_planning_table.py -> v2/paper_data/pusht_planning.*, paper/figs/v2/pusht_planning.*).
# usage: bash experiments/v2/pusht_planning.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
LOG=$REPO/v2/logs/$1
mkdir -p "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
RUNS="P_seqflow_lam0.11 P_dfseqflow_lam0.11"
fail=0
for r in $RUNS; do
  python -u fmjepa/plan_lewm.py export $r > "$LOG/export_$r.log" 2>&1 \
    && echo "exported $r: $(cat "$STABLEWM_HOME/checkpoints/fmplan_$r/config.json" | tr -d '\n ' | cut -c1-400)" \
    || { fail=1; echo "export $r FAILED (see $LOG/export_$r.log)"; }
done
cd external/le-wm
EV="python -u eval.py --config-name=pusht.yaml +cache_dir=null"
PYTHONPATH=$REPO $EV policy=hf_pusht > "$LOG/plan_official.log" 2>&1 \
  || { fail=1; echo "official LeWM planning FAILED (see $LOG/plan_official.log)"; }
echo "official LeWM: $(grep -o "'success_rate': [0-9.]*" "$LOG/plan_official.log" | tail -1) ($(( ($(date +%s) - t0) / 60 )) min)"
for r in $RUNS; do
  [ -f "$STABLEWM_HOME/checkpoints/fmplan_$r/weights.pt" ] || continue
  PYTHONPATH=$REPO $EV policy=fmplan_$r/weights.pt > "$LOG/plan_$r.log" 2>&1 \
    || { fail=1; echo "planning $r FAILED (see $LOG/plan_$r.log)"; }
  echo "$r: $(grep -o "'success_rate': [0-9.]*" "$LOG/plan_$r.log" | tail -1) ($(( ($(date +%s) - t0) / 60 )) min)"
done
cd "$REPO"
python -u experiments/v2/pusht_planning_table.py "$LOG" 2>&1 | tee "$LOG/table.log" \
  || { fail=1; echo "table/figure FAILED"; }
kill $MON 2>/dev/null
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
