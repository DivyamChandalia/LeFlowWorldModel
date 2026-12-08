#!/bin/bash
# Teleport lambda screen, evaluation job (ONE small GPU job after the screen): RBF position probes + branching metrics
# for all 8 screen checkpoints (fmjepa/probe_eval_teleport.py), then the paper figures and tables
# (fmjepa/teleport_screen_figs.py -> paper/figs/v2/teleport/, v2/paper_data/teleport/).
# usage: bash experiments/v2/teleport/probes.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
MODELS=""
for l in 0.02 0.04 0.09 0.13; do MODELS="$MODELS lewm:tele_lewm_lam$l"; done
for l in 0.02 0.04 0.09 0.13; do MODELS="$MODELS T_seqflow_lam$l"; done
python -u fmjepa/probe_eval_teleport.py v2/probes/teleport $MODELS || exit 1
python -u fmjepa/teleport_screen_figs.py || exit 2
