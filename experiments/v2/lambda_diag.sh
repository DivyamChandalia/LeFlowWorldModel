#!/bin/bash
# Second-round diagnostics for the SIGReg-weight theory (fmjepa/lambda_diag.py; docs/lambda_theory.md Section 7), ONE
# A6000 job, no training (the user, 2026-12-10: "if you want to use compute for these you can a6000 prefferably"):
# reliability of the per-direction loss rho_k on disjoint window sets (is the shallow water-filling slope measurement
# noise?), SIGReg's measured marginal cost per direction on real vs Gaussian latents (is it non-Gaussianity?), SIGReg
# on i.i.d.-like batches (fixes the first round's sorted batches), and Adam's preconditioned signal-to-noise of the
# prediction gradient as a function of the weight (a prediction of the R2 boundary, made before lodestar's R2 runs end).
# Checkpoints: Push-T S_seqflow_lam{0.01,0.04,0.11} (2 epochs), P_seqflow_lam{0.04,0.11} (10 epochs); teleport
# TA5_seqflow_lam0.16. Output: v2/runs/lambda_theory/diag/<name>.json, v2/paper_data/lambda_diag.{csv,md}.
# The VRAM holder runs from the start (Falcon's VRAM floor).
# usage: bash experiments/v2/lambda_diag.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=v2/logs/$1
OUT=v2/runs/lambda_theory/diag
mkdir -p "$LOG" "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOG/gpu_info.txt"
t0=$(date +%s)
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done ) \
  > "$LOG/gpu.csv" 2>&1 &
MON=$!
python -u v2/tools/vram_hold.py 0.25 8 8 0 > "$LOG/vram_hold.log" 2>&1 &
HOLD=$!
cleanup() { kill $HOLD $MON 2>/dev/null; }
export OMP_NUM_THREADS=4

# smoke check: one checkpoint, tiny sizes
rm -rf "$OUT/smoke"
if python -u fmjepa/lambda_diag.py run "$OUT/smoke" --smoke S_seqflow_lam0.11 > "$LOG/smoke.log" 2>&1 \
   && [ -f "$OUT/smoke/S_seqflow_lam0.11.json" ]; then
  echo "smoke check passed ($(( ($(date +%s) - t0) / 60 )) min)"
  rm -rf "$OUT/smoke"
else
  tail -40 "$LOG/smoke.log"
  echo "SMOKE CHECK FAILED"
  cleanup
  exit 1
fi

fail=0
python -u fmjepa/lambda_diag.py run "$OUT" S_seqflow_lam0.11 P_seqflow_lam0.11 P_seqflow_lam0.04 S_seqflow_lam0.04 \
  S_seqflow_lam0.01 > "$LOG/pusht.log" 2>&1 || fail=1
FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train python -u fmjepa/lambda_diag.py run "$OUT" \
  TA5_seqflow_lam0.16 > "$LOG/teleport.log" 2>&1 || fail=1
grep -h "lam \|FAILED" "$LOG/pusht.log" "$LOG/teleport.log" | cut -c1-500
python -u fmjepa/lambda_diag.py summary "$OUT" > "$LOG/summary.log" 2>&1 || fail=1
cat "$LOG/summary.log"
cleanup
echo "done in $(( ($(date +%s) - t0) / 60 )) min, fail=$fail"
exit $fail
