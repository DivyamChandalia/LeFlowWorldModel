#!/bin/bash
# Re-render the failure-mode figures and their tables from saved run data (CPU only, no training):
#   paper/figs/v2/r2r3_losses_vs_quality.*  + v2/paper_data/pusht_r2r3.*   (R2 / R3 at LeWM's scale)
#   paper/figs/v2/r2_noise.*                + v2/paper_data/pusht_r2_noise.* (causal test of the R2 mechanism)
#   paper/figs/v2/lambda_theory{,_paper}.*   + v2/paper_data/lambda_theory.*  (SIGReg-weight theory checks; _paper: 3 panels)
#   paper/figs/v2/teleport/imagination_goal_paper.*  (Fig. 1, redrawn from the saved rollouts v2/runs/teleport_gif/clip.json)
# usage: bash experiments/v2/render_r2_figs.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=v2/logs/$1
mkdir -p "$LOG"
fail=0
for f in make_r2r3_fig make_r2_noise_fig make_lambda_theory_fig; do
  python -u paper/figs/v2/$f.py > "$LOG/$f.log" 2>&1 && echo "$f ok" || { fail=1; echo "$f FAILED"; tail -20 "$LOG/$f.log"; }
done
python -u fmjepa/teleport_gif_run.py v2/runs/teleport_gif --paper-only > "$LOG/imagination_goal_paper.log" 2>&1 \
  && echo "imagination_goal_paper ok" || { fail=1; echo "imagination_goal_paper FAILED"; tail -20 "$LOG/imagination_goal_paper.log"; }
exit $fail
