#!/bin/bash
# Real-maze check of the six final teleport actor-critics (before / after one round of real-data correction, for LeWM,
# seq-flow and DF seq-flow) on 500 random start-goal pairs instead of OGBench's five tasks (the user, 2026-12-08: "we
# should check over way more tasks", then "submit"). ONE CPU-only job, float32 (fmjepa/teleport_ac_wide.py): the pairs,
# OGBench's two oracles on them, the six policies in parallel, then the table v2/paper_data/teleport/ac_wide.{csv,md}.
# Smoke check first (4 pairs, 50-step episodes, one policy, the table into a scratch folder; stop on failure).
# usage: bash experiments/v2/teleport/ac_wide.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
NAME=$1
LOG=v2/logs/$NAME
OUT=v2/runs/teleport_wide
mkdir -p "$LOG"
t0=$(date +%s)
nproc > "$LOG/nproc.txt"
python -m py_compile fmjepa/teleport_ac_wide.py fmjepa/teleport_ac_wide_run.py fmjepa/teleport_env.py \
  fmjepa/teleport_ac_final.py 2> "$LOG/py_compile.log" || { cat "$LOG/py_compile.log"; echo "py_compile FAILED"; exit 1; }
unset LOCAL_DATASET_DIR
export CUDA_VISIBLE_DEVICES="" FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train
export OMP_NUM_THREADS=2 AC_THREADS=2 AC_WORKERS=3 AC_SLOTS=12
W="python -u fmjepa/teleport_ac_wide_run.py"
POL=(
  "lewm_pi0:v2/runs/teleport_ac/AC_TA5_lewm_lam0.13"
  "seqflow_pi0:v2/runs/teleport_ac/AC_TA5_seqflow_lam0.16"
  "df_pi0:v2/runs/teleport_ac/AC_TA5_dfseqflow_lam0.16"
  "lewm_pi1:v2/runs/teleport_ft2_lw/AC_TA5_lewm_lam0.13_ftdA"
  "seqflow_pi1:v2/runs/teleport_ft2_sf/AC_TA5_seqflow_lam0.16_ftdA"
  "df_pi1:v2/runs/teleport_ft2/AC_TA5_dfseqflow_lam0.16_ftdA"
)
for p in "${POL[@]}"; do [ -f "${p#*:}/ac_15000.pt" ] || { echo "missing ${p#*:}/ac_15000.pt"; exit 1; }; done

# 0. smoke check: 4 pairs, 50-step episodes, the oracles, one policy (DF before correction), the table
SM=v2/tmp/acwide_smoke_$NAME
rm -rf "$SM"
if env SMOKE=1 N_PAIRS=4 AC_MAX_STEPS=50 AC_WORKERS=2 AC_SLOTS=2 bash -c "$W pairs $SM && $W experts $SM \
     && $W policy $SM v2/runs/teleport_ac/AC_TA5_dfseqflow_lam0.16 15000 df_pi0 && $W table $SM" > "$LOG/smoke.log" 2>&1 \
   && [ -f "$SM/tables/ac_wide.md" ]; then
  grep -h "pairs from\|expert_\|df_pi0\|ready in" "$LOG/smoke.log"
  echo "smoke check passed in $(( ($(date +%s) - t0) / 60 )) min"
  rm -rf "$SM"
else
  tail -40 "$LOG/smoke.log"
  echo "SMOKE CHECK FAILED"
  exit 1
fi

# 1. pairs, then the oracles and the six policies in parallel
fail=0
$W pairs "$OUT" 2>&1 | tee "$LOG/pairs.log" || { echo "pairs FAILED"; exit 1; }
env AC_WORKERS=2 AC_SLOTS=4 $W experts "$OUT" > "$LOG/experts.log" 2>&1 &
pids=($!)
names=(experts)
for p in "${POL[@]}"; do
  n=${p%%:*}
  $W policy "$OUT" "${p#*:}" 15000 "$n" > "$LOG/policy_$n.log" 2>&1 &
  pids+=($!)
  names+=("$n")
done
for i in "${!pids[@]}"; do
  lf=$LOG/policy_${names[$i]}.log
  [ "${names[$i]}" = experts ] && lf=$LOG/experts.log
  if wait "${pids[$i]}"; then
    echo "${names[$i]} done ($(( ($(date +%s) - t0) / 60 )) min): $(tail -1 "$lf")"
  else
    fail=1
    echo "${names[$i]} FAILED (see $LOG)"
  fi
done

# 2. table
$W table "$OUT" 2>&1 | tee "$LOG/table.log" || { fail=1; echo "table FAILED"; }
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
