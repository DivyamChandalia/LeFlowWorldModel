#!/bin/bash
# Teleport lambda screen, ONE A6000 job: the 8 runs of screen.cmds side by side (pack.sh, MPS).
# The training file is copied to RAM and both arms read it through LOCAL_DATASET_DIR (LeWM's own convention; our
# teleport_data.LeWMTeleport honours it too). STABLEWM_HOME stays on the repo, so LeWM's save_pretrained checkpoints
# persist (pack.sh's STAGE_DATA would redirect STABLEWM_HOME to /dev/shm and lose them).
# usage: bash experiments/v2/teleport/screen.sh LOGDIR
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=$1
mkdir -p "$LOG" /dev/shm/stablewm/datasets
t0=$(date +%s)
cp "$STABLEWM_HOME/datasets/pointmaze_teleport_train.h5" /dev/shm/stablewm/datasets/
echo "staged pointmaze_teleport_train.h5 to RAM in $(( $(date +%s) - t0 )) s"
export LOCAL_DATASET_DIR=/dev/shm/stablewm
MPS=1 STAGE_DATA=0 bash experiments/v2/pack.sh experiments/v2/teleport/screen.cmds "$LOG"
