#!/bin/bash
# Run several training runs side by side inside ONE GPU job (Falcon: H100 jobs must pack runs to stay above the
# 75% GPU-util / VRAM floor). One command per line of CMDFILE ('#' lines and blank lines are skipped); each run logs
# to LOGDIR/<n>.log, GPU utilisation and memory are sampled every 30 s into LOGDIR/gpu.csv. Exits non-zero if any
# run failed.
#   env MPS=1         start NVIDIA MPS inside the job so the runs' kernels can overlap instead of time-slicing
#   env STAGE_DATA=1  copy $STABLEWM_HOME/datasets/<files in STAGE_FILES> to /dev/shm first and read them from RAM
# usage: bash experiments/v2/pack.sh CMDFILE LOGDIR
set -uo pipefail
CMDS=$1
LOGDIR=$2
mkdir -p "$LOGDIR"
cd "$(dirname "$0")/../.."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$LOGDIR/gpu_info.txt"
if [ "${STAGE_DATA:-0}" = 1 ]; then
  dst=/dev/shm/stablewm/datasets
  mkdir -p "$dst"
  for f in ${STAGE_FILES:-pusht_expert_train.h5}; do
    t0=$(date +%s); cp "$STABLEWM_HOME/datasets/$f" "$dst/"; echo "staged $f to RAM in $(( $(date +%s) - t0 )) s"
  done
  export STABLEWM_HOME=/dev/shm/stablewm
fi
if [ "${MPS:-0}" = 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then echo "MPS started"; else echo "MPS unavailable: runs will time-slice"; fi
fi
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 30; done ) \
  > "$LOGDIR/gpu.csv" 2>&1 &
MON=$!
pids=()
n=0
while IFS= read -r cmd || [ -n "$cmd" ]; do
  if [ -z "$cmd" ] || [[ "$cmd" == \#* ]]; then continue; fi
  # per-run compile caches on the pod's local disk: runs compiling at once on a shared cache on beegfs raced
  # (one read another's half-written Triton metadata and crashed)
  TRITON_CACHE_DIR=/tmp/compile-cache/$n/triton TORCHINDUCTOR_CACHE_DIR=/tmp/compile-cache/$n/inductor \
    bash -c "$cmd" > "$LOGDIR/$n.log" 2>&1 &
  pids+=($!)
  echo "run $n (pid $!): $cmd"
  n=$((n + 1))
done < "$CMDS"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
kill "$MON" 2>/dev/null
if [ "${MPS:-0}" = 1 ]; then echo quit | nvidia-cuda-mps-control 2>/dev/null; fi
echo "all $n runs finished, fail=$fail"
exit $fail
