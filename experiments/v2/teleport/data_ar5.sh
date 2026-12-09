#!/bin/bash
# Decision-rate teleport data (the user, 2026-12-07: "match the decision rate ... generate the training data with action
# repeat of 5" + "and frameskip 5 as well"), ONE CPU job (32 CPUs, no GPU, as the first render job alabasta):
#   1. fmjepa/gen_teleport_ar5.py: OGBench's pointmaze-teleport expert (navigate 5000 x 1001 steps, stitch 25000 x 201,
#      noise 0.5; validation a tenth more), each action held 5 steps, one stored row per decision
#      -> home/.ogbench/data_ar5/*.npz (~0.2 GB)
#   2. fmjepa/render_teleport_ar5_h5.py: 64 px frames, the same renderer / camera / layout as the current data
#      -> home/.stable_worldmodel/datasets/pointmaze_teleport_ar5_{train,val}.h5 (~15 GB) + counts json
# usage: bash experiments/v2/teleport/data_ar5.sh LOGNAME
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
LOG=v2/logs/$1
mkdir -p "$LOG"
t0=$(date +%s)
export OGBENCH_DIR_AR5=$REPO/home/.ogbench/data_ar5
python -m py_compile fmjepa/gen_teleport_ar5.py fmjepa/render_teleport_ar5_h5.py 2> "$LOG/py_compile.log" \
  && echo "scripts compile" || echo "py_compile FAILED (see $LOG/py_compile.log)"
python -u fmjepa/gen_teleport_ar5.py --workers 31 > "$LOG/gen.log" 2>&1 \
  || { cat "$LOG/gen.log" | tail -30; echo "generation FAILED"; exit 1; }
cat "$LOG/gen.log"
echo "generated in $(( ($(date +%s) - t0) / 60 )) min"
LD_LIBRARY_PATH=home/glenv/lib MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
  XDG_RUNTIME_DIR=/dev/shm __EGL_VENDOR_LIBRARY_DIRS=home/glenv/share/glvnd/egl_vendor.d RENDER_SHADOWSIZE=512 \
  python -u fmjepa/render_teleport_ar5_h5.py --workers 31 > "$LOG/render.log" 2>&1
st=$?
grep -v "rendered" "$LOG/render.log" | tail -25
echo "done in $(( ($(date +%s) - t0) / 60 )) min, render exit $st"
exit $st
