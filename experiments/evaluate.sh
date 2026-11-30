#!/bin/bash
# Evaluation commands behind every result in paper/main.tex, grouped by result. Run from the repository root after
# training the models in experiments/runs.tsv (checkpoints land in ~/.stable_worldmodel/fmjepa_ckpt/<run>.pt).
# Each block can be run on its own; outputs go to the paths the figure script reads (paper/figs/make_figs.py).
set -euo pipefail
cd "$(dirname "$0")/.."
# This script rewrites the archived results (paper/data, fmjepa/runs, fmjepa/logs) in place. Keep the archive intact:
#   cp -r . ../LeFlowWorldModel-rerun && cd ../LeFlowWorldModel-rerun && RERUN_IN_COPY=1 bash experiments/evaluate.sh
if [ -f ARCHIVED_RESULTS ] && [ -z "${RERUN_IN_COPY:-}" ]; then
  echo "refusing to overwrite the archived results; run in a copy (see the comment at the top of this script)"; exit 1
fi
PY=${PY:-python}
PUSHT_MAIN="LC_lewm_lam020_20k LC_lewm_lam020_20k_s1 LC_flow_lam025_20k LC_flow_lam025_20k_s1 DF_min9_lam025_20k DF_min9_lam025_20k_s1"
mkdir -p fmjepa/logs

## Push-T planning success (Sec. VI, Fig. 5c): 4 planning seeds x 2 training seeds, 50 held-out starts each.
## Writes fmjepa/runs/plan_pusht_heldout/<run>_h3_<seed>.json (full and position-only success).
for r in $PUSHT_MAIN; do for s in 42 43 44 45; do (cd fmjepa && $PY plan_pusht.py $r --hist 3 --seed $s --K_pred 1); done; done
## larger search and sampled rollouts (Appendix C): seq-flow + DF with 900 CEM candidates and/or K=4 samples
for s in 42 43 44 45; do
  (cd fmjepa && $PY plan_pusht.py DF_min9_lam025_20k --hist 3 --seed $s --K_pred 1 --cem_samples 900 --tag _cem900)
  (cd fmjepa && $PY plan_pusht.py DF_min9_lam025_20k --hist 3 --seed $s --K_pred 4 --cem_samples 900 --tag _cem900_K4)
  (cd fmjepa && $PY plan_pusht.py DF_min9_lam025_20k --hist 3 --seed $s --K_pred 4 --tag _K4)
done
## short planning screens (Appendix B, C): 4k-step lambda sweep and path-gradient runs (2 planning seeds),
## uniform noise levels (4k: 2 seeds; 20k: 4 seeds). LeWM is planned with its deterministic predictor.
for s in 42 43; do
  for r in LS_lewm_lam010 LS_lewm_lam020 LS_lewm_lam045 LS_lewm_lam090 LS_lewm_lam180; do (cd fmjepa && $PY plan_pusht.py $r --hist 3 --seed $s); done
  for r in LS_flow_lam0075 LS_flow_lam015 LS_flow_lam025 LS_flow_lam037 SG_pusht_lam015 SG_pusht_lam025 SG_pusht_lam037 SD_pusht_unif; do
    (cd fmjepa && $PY plan_pusht.py $r --hist 3 --seed $s --K_pred 1); done
done
for r in SDU_flow_20k SDU_df_20k; do for s in 42 43 44 45; do (cd fmjepa && $PY plan_pusht.py $r --hist 3 --seed $s --K_pred 1); done; done
## trivial baselines (do-nothing, random actions) and the model-free dataset-action replay (96.5%)
(cd fmjepa && $PY baseline_pusht.py && $PY replay_data.py 42 43 44 45)

## Rollout error vs copying (Fig. 6) and its dependence on K (Fig. 9a,b)
(cd fmjepa && PROBE=1 $PY diag_rollout.py LC_lewm_lam020_20k LC_flow_lam025_20k DF_min9_lam025_20k L0d_det_det_20k \
    T58_lam037 TDF_min9_lam037 TR_lewm_lam037)

## Long open-loop rollouts decoded to positions (Fig. 8): RBF probe, and the latent-variance reference
PROBE_KIND=rbf DEV=cuda R=18 DRAWS=8 $PY -u fmjepa/diag_longroll.py paper/data/longroll_rbf LC_lewm_lam020_20k LC_flow_lam025_20k DF_min9_lam025_20k
DEV=cuda R=18 DRAWS=8 $PY -u fmjepa/diag_longroll.py paper/data/longroll_v2 LC_lewm_lam020_20k LC_flow_lam025_20k DF_min9_lam025_20k

## Block orientation probes (Sec. VI)
(cd fmjepa && $PY diag_angle.py LC_lewm_lam020_20k LC_lewm_lam020_20k_s1 LC_flow_lam025_20k DF_min9_lam025_20k)
## the official LeWM checkpoint on the same probe split (huggingface.co/quentinll/lewm-pusht: weights.pt + config.json
## in ~/.stable_worldmodel/checkpoints/hf_pusht/); the five-frame-history pair reports its angle probe in
## fmjepa/runs/H5_action_{control,mask50}/result.json at the end of training
(cd fmjepa && $PY diag_angle_official.py)

## Endpoint optimism (Fig. 7, Sec. VII): one open-loop CEM plan vs the dataset actions, both training seeds
mkdir -p paper/data/heldout/pexploit_seeds
for r in $PUSHT_MAIN; do for s in 42 43 44 45; do
  (cd fmjepa && SEED=$s N=50 DUMP=../paper/data/heldout/pexploit_seeds/s$s $PY diag_pexploit.py $r)
done; done

## Compounding error, teacher-forced vs autoregressive (Fig. 10). The figure reads these two logs.
(cd fmjepa && N=30 $PY diag_compound.py LC_lewm_lam020_20k > logs/compound_bnfix.log 2>&1)
(cd fmjepa && N=30 $PY diag_compound.py LC_flow_lam025_20k DF_min9_lam025_20k > logs/heldout_compound_fix.log 2>&1)

## CEM candidate pool, executed in the simulator (Sec. VII)
for r in LC_lewm_lam020_20k LC_flow_lam025_20k DF_min9_lam025_20k; do
  $PY -u fmjepa/diag_cem_pool.py $r --output-dir paper/data/heldout/cem_pool
done

## Teleport branching, landing probes and shared-coordinate energy scores (Fig. 1, 5a,b; Sec. VI).
## K=16 unmasked (Fig. 1), K=16 with post-jump actions masked (leakage control, seeds), K=8 pair for the leakage test.
(cd fmjepa && EXTRA=1 K=16 DUMP=runs/tele_samples_T58_K16_fixed.npz $PY diag_teleport.py T58_lam037)
(cd fmjepa && EXTRA=1 K=16 DUMP=runs/tele_samples_TR_lewm037_fixed.npz $PY diag_teleport.py TR_lewm_lam037)
(cd fmjepa && EXTRA=1 K=16 $PY diag_teleport.py TDF_min9_lam037 TR_lewm_lam02 T0_det_det)
(cd fmjepa && MASK_POSTJUMP=1 EXTRA=1 K=16 DUMP=runs/tele_samples_T58_K16_masked_fixed.npz $PY diag_teleport.py T58_lam037)
(cd fmjepa && MASK_POSTJUMP=1 EXTRA=1 K=16 DUMP=runs/tele_samples_T58_s1_masked.npz $PY diag_teleport.py T58_lam037_s1)
(cd fmjepa && MASK_POSTJUMP=1 EXTRA=1 K=16 $PY diag_teleport.py TR_lewm_lam037 TR_lewm_lam037_s1)
(cd fmjepa && K=8 DUMP=runs/tele_samples_T58_K8.npz $PY diag_teleport.py T58_lam037)
(cd fmjepa && MASK_POSTJUMP=1 K=8 DUMP=runs/tele_samples_T58_K8_masked.npz $PY diag_teleport.py T58_lam037)
(cd fmjepa && $PY diag_tele_leak.py)   # leakage, per-window coverage, exit masses, chance level
## teleport lambda sweep (Fig. 4a) and the R3 sample plot (Fig. 3e)
(cd fmjepa && EXTRA=1 K=16 $PY diag_teleport.py TR_flow_lam02 T58_lam037 TR_flow_lam05 TR_flow_lam09)
(cd fmjepa && EXTRA=1 K=8 DUMP=runs/tele_samples_T58_lam015_K8.npz $PY diag_teleport.py T58_lam015)
## valid fraction vs K (Fig. 9c)
for k in 1 2 4 8 16; do (cd fmjepa && K=$k $PY diag_teleport.py T58_lam037 TDF_min9_lam037); done

## Teleport endpoint check (Appendix C): CEM plan vs the recorded route, predicted vs actual goal distance, 10 episodes
## (LeWM T0_det_det, seq-flow K=1, seq-flow K=8 with a soft expected utility over 4 samples, temperature 40)
(cd fmjepa && CEM="LeWM n1,flow K1,flow K8 n4 soft40" $PY diag_tdecide.py 10)

## Predictor or encoder: small heads on frozen latents of each encoder (Sec. VI)
$PY -u fmjepa/diag_tele_heads.py paper/data/heads/teleport_heads.npz

## Teleport goals that require the teleporter, and planning on them (Sec. VI)
$PY -u fmjepa/teleport_goals.py paper/data/teleport_required/goals.json --episodes 50 --budget 40 --seed 0
C1=(--goal-set paper/data/teleport_required/goals.json --output-dir paper/data/teleport_required/bnfix --episodes 50 --budget 40 --replan 2 --seed 0)
$PY -u fmjepa/plan_tele.py TR_lewm_lam037 "${C1[@]}" --tag _lewm --K_pred 1
$PY -u fmjepa/plan_tele.py T58_lam037 "${C1[@]}" --tag _k1 --K_pred 1
$PY -u fmjepa/plan_tele.py T58_lam037 "${C1[@]}" --tag _k4 --K_pred 4
$PY -u fmjepa/plan_tele.py T58_lam037 "${C1[@]}" --tag _mean --K_pred 4 --n 8 --agg mean
$PY -u fmjepa/plan_tele.py T58_lam037 "${C1[@]}" --tag _cvar --K_pred 4 --n 8 --agg cvar

## Figures. Panels drawn from the result files above are read directly. Values typed into paper/figs/make_figs.py
## (update them by hand after a rerun; the comment above each names its source log in fmjepa/logs/):
##   fig_lambda_phase  Fig. 4   LS_*.log FINAL lines (Push-T sweep), diag_teleport_lam.log / diag_teleport_r3chk.log
##   fig_results       Fig. 5ab teleclean_unmasked.log (probe error, copy-normalised energy score)
##   fig_rollout       Fig. 6   diag_rollout_K.log, diag_rollout_lamlewm.log, diag_rollout_tele*.log
##   fig_k_effect      Fig. 9   diag_rollout_K.log, diag_rollout_tele*.log, chain_KDF.out (DF) and the K loop above
## then update the typed-in values listed above, and redraw the figures as a separate step (see README).
